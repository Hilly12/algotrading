"""Event-driven strategies from '151 Trading Strategies'.

Implements:
- MergerArbStrategy (Section 3.16): After an M&A announcement, go long the
  target and short the acquirer (risk arbitrage / merger arbitrage).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.strategy import Strategy, DataRequirements
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.types import AssetClass, Timeframe


class MergerArbStrategy(Strategy):
    """Merger arbitrage / risk arbitrage (Section 3.16).

    After an M&A announcement where acquirer A offers to buy target T at price
    P (cash or stock), the target typically trades at a discount to the offer
    price.  The strategy captures the spread:

    * **Cash deal**: long target T.  Profit = offer_price - current_price(T).
    * **Stock deal** (exchange ratio R): long target T, short R shares of
      acquirer A.  Profit = R * A - T (should converge to 0 at close).

    The strategy receives deal information via *kwargs*:
        kwargs["deals"] : list[dict], each dict containing:
            - "target": str (target ticker)
            - "acquirer": str (acquirer ticker)
            - "offer_price": float (per-share offer in cash deals)
            - "exchange_ratio": float | None (shares of A per share of T)
            - "deal_type": "cash" | "stock" | "mixed"
            - "expected_close_date": str | datetime (when the deal is expected to close)
            - "deal_probability": float (estimated probability of completion, 0-1)

    Parameters
    ----------
    symbols : list[str]
        Universe (should include both targets and acquirers).
    min_spread_pct : float
        Minimum annualized spread to enter the trade (default 0.04 = 4%).
    max_days_to_close : int
        Do not trade if expected close is more than this many days out (default 365).
    """

    name: str = "Merger Arbitrage (3.16)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "min_spread_pct": 0.04,
            "max_days_to_close": 365,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        deals: list[dict] | None = kwargs.get("deals")
        if not deals:
            # Without deal announcements we cannot generate signals.
            # Attempt heuristic detection: look for large volume spikes
            # coinciding with price jumps (proxy for M&A announcement).
            deals = self._detect_deals_heuristic(data)

        for deal in deals:
            target = deal.get("target", "")
            acquirer = deal.get("acquirer", "")
            deal_type = deal.get("deal_type", "cash")
            offer_price = deal.get("offer_price", 0.0)
            exchange_ratio = deal.get("exchange_ratio")
            deal_prob = deal.get("deal_probability", 0.85)
            expected_close = deal.get("expected_close_date")

            # Days to close
            if expected_close:
                if isinstance(expected_close, str):
                    try:
                        expected_close = datetime.fromisoformat(expected_close)
                    except ValueError:
                        expected_close = None
                if expected_close:
                    days_to_close = (expected_close - now).days
                    if days_to_close <= 0 or days_to_close > self.max_days_to_close:
                        continue
                else:
                    days_to_close = 90  # default assumption
            else:
                days_to_close = 90

            # Get current prices
            target_df = data.get(target)
            if target_df is None or target_df.empty:
                continue
            target_price = float(target_df["Close"].iloc[-1])

            if deal_type == "cash":
                if offer_price <= 0:
                    continue
                raw_spread = offer_price - target_price
                spread_pct = raw_spread / target_price
            elif deal_type in ("stock", "mixed"):
                acquirer_df = data.get(acquirer)
                if acquirer_df is None or acquirer_df.empty:
                    continue
                acquirer_price = float(acquirer_df["Close"].iloc[-1])
                if exchange_ratio is None or exchange_ratio <= 0:
                    continue
                implied_offer = exchange_ratio * acquirer_price
                if deal_type == "mixed" and offer_price > 0:
                    implied_offer += offer_price  # cash component
                raw_spread = implied_offer - target_price
                spread_pct = raw_spread / target_price
            else:
                continue

            # Annualize the spread
            annualized_spread = spread_pct * (365 / max(days_to_close, 1))

            # Risk-adjusted: multiply by deal probability
            expected_return = annualized_spread * deal_prob

            if expected_return < self.min_spread_pct:
                continue

            strength = min(expected_return / 0.20, 1.0)  # 20% annualized = strength 1

            if deal_type == "cash":
                # Long target only
                signals.append(Signal(
                    timestamp=now,
                    symbol=target,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    take_profit=offer_price,
                    metadata={
                        "deal_type": deal_type,
                        "offer_price": offer_price,
                        "spread_pct": spread_pct,
                        "annualized_spread": annualized_spread,
                        "deal_probability": deal_prob,
                        "days_to_close": days_to_close,
                    },
                ))
            else:
                # Long target, short acquirer
                signals.append(Signal(
                    timestamp=now,
                    symbol=target,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    metadata={
                        "deal_type": deal_type,
                        "exchange_ratio": exchange_ratio,
                        "spread_pct": spread_pct,
                        "annualized_spread": annualized_spread,
                        "deal_probability": deal_prob,
                        "days_to_close": days_to_close,
                        "acquirer": acquirer,
                    },
                    legs=[
                        SignalLeg(symbol=target, signal_type=SignalType.LONG, ratio=1.0),
                        SignalLeg(
                            symbol=acquirer,
                            signal_type=SignalType.SHORT,
                            ratio=abs(exchange_ratio) if exchange_ratio else 1.0,
                        ),
                    ],
                ))

        return signals

    # ------------------------------------------------------------------
    # Heuristic deal detection (fallback)
    # ------------------------------------------------------------------

    def _detect_deals_heuristic(self, data: dict[str, pd.DataFrame]) -> list[dict]:
        """Attempt to detect potential M&A events from price/volume patterns.

        This is a rough heuristic: a stock that gapped up >10% on >3x average
        volume may be a takeover target.  Without additional data we cannot
        identify the acquirer, so we produce cash-deal-like signals only.
        """
        detected: list[dict] = []

        for symbol in self.symbols:
            df = data.get(symbol)
            if df is None or len(df) < 60:
                continue

            close = df["Close"]
            volume = df["Volume"]
            ret = close.pct_change()

            avg_vol = volume.rolling(60).mean()
            vol_ratio = volume / avg_vol

            # Check the last 5 bars for a potential M&A event
            for offset in range(1, min(6, len(df))):
                idx = -offset
                if ret.iloc[idx] > 0.10 and vol_ratio.iloc[idx] > 3.0:
                    # Possible takeover -- estimate offer price as current price
                    # + small premium (since price already jumped)
                    current_price = float(close.iloc[-1])
                    jump_price = float(close.iloc[idx])
                    # Assume offer is ~5% above the jump price
                    offer_est = jump_price * 1.05
                    if offer_est > current_price:
                        detected.append({
                            "target": symbol,
                            "acquirer": "",
                            "deal_type": "cash",
                            "offer_price": offer_est,
                            "exchange_ratio": None,
                            "deal_probability": 0.70,
                            "expected_close_date": None,
                        })
                    break

        return detected

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=90,
        )

"""Pairs trading strategy from '151 Trading Strategies'.

Implements:
- PairsTradingStrategy (Section 3.8): Find cointegrated pairs, trade the
  spread z-score when it crosses entry / exit thresholds.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.strategy import Strategy, DataRequirements
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.types import AssetClass, Timeframe
from algotrading.core.utils import rolling_zscore, half_life
from algotrading.indicators.statistics import (
    cointegration_test,
    find_cointegrated_pairs,
    adf_test,
    hurst_exponent,
)


class PairsTradingStrategy(Strategy):
    """Cointegration-based pairs trading (Section 3.8).

    1. Discovery phase: test all symbol pairs for cointegration using the
       Engle-Granger two-step method.
    2. Trading phase: for each cointegrated pair, compute the spread
       (Y - beta * X), calculate a rolling z-score, and enter when the
       z-score exceeds the entry threshold.  Exit when it reverts past
       the exit threshold.
    3. Stop-loss: exit if the z-score exceeds the stop threshold (spread
       divergence too large).

    Parameters
    ----------
    symbols : list[str]
        Universe of stock tickers (all-vs-all pairs tested).
    coint_pvalue : float
        Maximum p-value for the Engle-Granger test (default 0.05).
    formation_period : int
        Number of bars used for cointegration estimation (default 252).
    zscore_window : int
        Rolling z-score window on the spread (default 60).
    entry_z : float
        Z-score entry threshold (default 2.0).
    exit_z : float
        Z-score exit threshold (default 0.5).
    stop_z : float
        Z-score stop-loss threshold (default 4.0).
    max_pairs : int
        Maximum number of pairs to trade simultaneously (default 10).
    recalibrate_every : int
        Re-estimate hedge ratios every N bars (default 60).
    """

    name: str = "Pairs Trading (3.8)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "coint_pvalue": 0.05,
            "formation_period": 252,
            "zscore_window": 60,
            "entry_z": 2.0,
            "exit_z": 0.5,
            "stop_z": 4.0,
            "max_pairs": 10,
            "recalibrate_every": 60,
        }
        defaults.update(params)
        super().__init__(**defaults)

        # Internal state
        self._pairs: list[dict] = []  # discovered pairs with hedge ratios
        self._last_calibration: int = 0

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    def _discover_pairs(self, data: dict[str, pd.DataFrame]) -> list[dict]:
        """Run cointegration tests on all symbol pairs."""
        # Build price DataFrame
        prices: dict[str, pd.Series] = {}
        for sym in self.symbols:
            df = data.get(sym)
            if df is not None and len(df) >= self.formation_period:
                prices[sym] = df["Close"].iloc[-self.formation_period:]

        if len(prices) < 2:
            return []

        price_df = pd.DataFrame(prices).dropna()
        if len(price_df) < 30:
            return []

        raw_pairs = find_cointegrated_pairs(price_df, self.coint_pvalue)

        pairs_info: list[dict] = []
        for sym1, sym2, pval, hedge_ratio in raw_pairs[:self.max_pairs]:
            spread = price_df[sym1] - hedge_ratio * price_df[sym2]
            hl = half_life(spread)
            h = hurst_exponent(spread)
            pairs_info.append({
                "sym1": sym1,
                "sym2": sym2,
                "p_value": pval,
                "hedge_ratio": hedge_ratio,
                "half_life": hl,
                "hurst": h,
            })

        # Prefer pairs with short half-life and low Hurst exponent
        pairs_info.sort(key=lambda p: (p["hurst"], p["half_life"]))
        return pairs_info[:self.max_pairs]

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Recalibrate periodically
        bar_count = 0
        sample_sym = next((s for s in self.symbols if s in data), None)
        if sample_sym:
            bar_count = len(data[sample_sym])

        if not self._pairs or (bar_count - self._last_calibration >= self.recalibrate_every):
            self._pairs = self._discover_pairs(data)
            self._last_calibration = bar_count

        if not self._pairs:
            return signals

        for pair in self._pairs:
            sym1, sym2, hr = pair["sym1"], pair["sym2"], pair["hedge_ratio"]
            df1 = data.get(sym1)
            df2 = data.get(sym2)

            if df1 is None or df2 is None:
                continue
            if len(df1) < self.zscore_window + 5 or len(df2) < self.zscore_window + 5:
                continue

            close1 = df1["Close"]
            close2 = df2["Close"]

            # Align
            spread_df = pd.DataFrame({"s1": close1, "s2": close2}).dropna()
            if len(spread_df) < self.zscore_window + 5:
                continue

            spread = spread_df["s1"] - hr * spread_df["s2"]
            z = rolling_zscore(spread, self.zscore_window)

            if z.dropna().empty:
                continue

            current_z = float(z.iloc[-1])
            if np.isnan(current_z):
                continue

            # Stop-loss
            if abs(current_z) >= self.stop_z:
                signals.append(Signal(
                    timestamp=now,
                    symbol=sym1,
                    signal_type=SignalType.EXIT,
                    strength=1.0,
                    metadata={"pair": f"{sym1}/{sym2}", "z_score": current_z, "reason": "stop"},
                    legs=[
                        SignalLeg(symbol=sym1, signal_type=SignalType.EXIT),
                        SignalLeg(symbol=sym2, signal_type=SignalType.EXIT),
                    ],
                ))
                continue

            # Entry: spread too high => short spread (short sym1, long sym2)
            if current_z >= self.entry_z:
                strength = min(current_z / (self.entry_z * 2), 1.0)
                signals.append(Signal(
                    timestamp=now,
                    symbol=sym1,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    target_weight=-0.5 / max(len(self._pairs), 1),
                    metadata={
                        "pair": f"{sym1}/{sym2}",
                        "z_score": current_z,
                        "hedge_ratio": hr,
                        "half_life": pair["half_life"],
                    },
                    legs=[
                        SignalLeg(symbol=sym1, signal_type=SignalType.SHORT, ratio=1.0),
                        SignalLeg(symbol=sym2, signal_type=SignalType.LONG, ratio=abs(hr)),
                    ],
                ))

            # Entry: spread too low => long spread (long sym1, short sym2)
            elif current_z <= -self.entry_z:
                strength = min(abs(current_z) / (self.entry_z * 2), 1.0)
                signals.append(Signal(
                    timestamp=now,
                    symbol=sym1,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    target_weight=0.5 / max(len(self._pairs), 1),
                    metadata={
                        "pair": f"{sym1}/{sym2}",
                        "z_score": current_z,
                        "hedge_ratio": hr,
                        "half_life": pair["half_life"],
                    },
                    legs=[
                        SignalLeg(symbol=sym1, signal_type=SignalType.LONG, ratio=1.0),
                        SignalLeg(symbol=sym2, signal_type=SignalType.SHORT, ratio=abs(hr)),
                    ],
                ))

            # Exit: spread reverted
            elif abs(current_z) <= self.exit_z:
                signals.append(Signal(
                    timestamp=now,
                    symbol=sym1,
                    signal_type=SignalType.EXIT,
                    strength=0.0,
                    metadata={"pair": f"{sym1}/{sym2}", "z_score": current_z, "reason": "revert"},
                    legs=[
                        SignalLeg(symbol=sym1, signal_type=SignalType.EXIT),
                        SignalLeg(symbol=sym2, signal_type=SignalType.EXIT),
                    ],
                ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.formation_period + 30,
        )

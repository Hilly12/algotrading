"""Index arbitrage strategies from '151 Trading Strategies'.

Implements:
- CashAndCarryArbitrage (Section 6.2): Compare index futures fair value
  F* = (S - D) * exp(r * T) to the actual futures price. If the basis
  exceeds transaction costs, go long cheap / short expensive side.
- IntradayETFArbitrage (Section 6.4): Exploit mispricings between two
  ETFs that track the same index using a bid/ask threshold kappa.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import computed_field

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe

# ---------------------------------------------------------------------------
# Section 6.2 -- Cash-and-Carry (Index Futures Arbitrage)
# ---------------------------------------------------------------------------


class CashAndCarryArbitrageConfig(Config):
    symbols: list[str]
    spot_symbol: str = "SPY"
    futures_symbol: str = "ES=F"
    risk_free_rate: float = 0.05
    dividend_yield: float = 0.015
    time_to_expiry: float = 0.25
    transaction_cost_bps: float = 5.0
    notional_weight: float = 1.0


class CashAndCarryArbitrage(Strategy[CashAndCarryArbitrageConfig]):
    """Cash-and-carry index futures arbitrage (Section 6.2).

    Computes the theoretical fair value of an index future:

        F* = (S - PV(D)) * exp(r * T)

    where:
        S   = current spot index level (or ETF price as a proxy)
        D   = present value of dividends expected before expiry
        r   = continuously compounded risk-free rate
        T   = time to futures expiry in years

    If the observed futures price F deviates from F* by more than
    transaction costs, an arbitrage opportunity exists:

    - F > F* + cost  -> "cash-and-carry": buy spot, short futures.
    - F < F* - cost  -> "reverse cash-and-carry": sell spot, buy futures.

    The strategy expects the futures price to be passed in kwargs or
    in a dedicated data key.

    Parameters
    ----------
    symbols : list[str]
        Typically contains [spot_symbol, futures_symbol].
    spot_symbol : str
        Ticker for the spot index / ETF (e.g. "SPY").
    futures_symbol : str
        Ticker for the index futures contract (e.g. "ES=F").
    risk_free_rate : float
        Annualized continuously compounded risk-free rate (default 0.05).
    dividend_yield : float
        Annualized continuous dividend yield of the index (default 0.015).
    time_to_expiry : float
        Time to futures expiry in years (default 0.25 = 3 months).
    transaction_cost_bps : float
        Round-trip transaction cost in basis points (default 5.0).
    notional_weight : float
        Target portfolio weight for each leg when a trade triggers (default 1.0).
    """

    name: str = "Cash-and-Carry Arbitrage (6.2)"
    asset_classes: list[AssetClass] = [AssetClass.INDEX, AssetClass.FUTURE]

    def _fair_value(self, spot: float) -> float:
        """Compute theoretical futures fair value."""
        r = self.config.risk_free_rate
        q = self.config.dividend_yield
        T = self.config.time_to_expiry
        # F* = S * exp((r - q) * T)
        return spot * np.exp((r - q) * T)

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        spot_df = data.get(self.config.spot_symbol)
        futures_df = data.get(self.config.futures_symbol)

        if spot_df is None or futures_df is None:
            return signals
        if len(spot_df) < 1 or len(futures_df) < 1:
            return signals

        spot_price = float(spot_df["Close"].iloc[-1])
        futures_price = float(futures_df["Close"].iloc[-1])

        fair_value = self._fair_value(spot_price)
        basis = futures_price - fair_value
        basis_bps = (basis / spot_price) * 10_000
        cost_bps = self.config.transaction_cost_bps

        # Strength proportional to how far basis exceeds cost
        excess_bps = abs(basis_bps) - cost_bps

        if basis_bps > cost_bps:
            # Futures expensive relative to fair value -> cash-and-carry
            # Buy spot, short futures
            strength = min(1.0, excess_bps / 20.0)
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.spot_symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    target_weight=self.config.notional_weight,
                    metadata={
                        "basis_bps": float(basis_bps),
                        "fair_value": fair_value,
                        "futures_price": futures_price,
                        "trade_type": "cash_and_carry",
                    },
                )
            )
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.futures_symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    target_weight=-self.config.notional_weight,
                    metadata={
                        "basis_bps": float(basis_bps),
                        "fair_value": fair_value,
                        "futures_price": futures_price,
                        "trade_type": "cash_and_carry",
                    },
                )
            )

        elif basis_bps < -cost_bps:
            # Futures cheap relative to fair value -> reverse cash-and-carry
            # Short spot, buy futures
            strength = min(1.0, excess_bps / 20.0)
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.spot_symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    target_weight=-self.config.notional_weight,
                    metadata={
                        "basis_bps": float(basis_bps),
                        "fair_value": fair_value,
                        "futures_price": futures_price,
                        "trade_type": "reverse_cash_and_carry",
                    },
                )
            )
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.futures_symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    target_weight=self.config.notional_weight,
                    metadata={
                        "basis_bps": float(basis_bps),
                        "fair_value": fair_value,
                        "futures_price": futures_price,
                        "trade_type": "reverse_cash_and_carry",
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        all_symbols = list(
            set(
                self.config.symbols
                + [self.config.spot_symbol, self.config.futures_symbol]
            )
        )
        return DataRequirements(
            symbols=all_symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=10,
        )


# ---------------------------------------------------------------------------
# Section 6.4 -- Intraday ETF Arbitrage
# ---------------------------------------------------------------------------


class IntradayETFArbitrageConfig(Config):
    etf_a: str
    etf_b: str
    hedge_ratio: float = 1.0
    kappa: float = 2.0
    exit_zscore: float = 0.5
    lookback: int = 60

    @computed_field
    @property
    def symbols(self) -> list[str]:
        return [self.etf_a, self.etf_b]


class IntradayETFArbitrage(Strategy[IntradayETFArbitrageConfig]):
    """Intraday ETF pair arbitrage (Section 6.4).

    When two ETFs track the same underlying index (e.g. SPY vs. IVV, or
    QQQ vs. TQQQ/3), temporary mispricings arise from asynchronous order
    flow. The strategy monitors the price ratio (or spread) between the
    two ETFs and trades when it deviates beyond a threshold kappa from
    its rolling mean.

    The mispricing is measured as:
        spread = price_A - hedge_ratio * price_B
        z-score = (spread - rolling_mean) / rolling_std

    Enter when |z-score| > kappa, exit when z-score reverts toward zero.

    This strategy works best on intraday timeframes (1-min to 15-min bars)
    but can also be run daily for slower arbitrage.

    Parameters
    ----------
    symbols : list[str]
        The two ETF tickers [etf_a, etf_b].
    etf_a : str
        First ETF ticker (default: first in symbols).
    etf_b : str
        Second ETF ticker (default: second in symbols).
    hedge_ratio : float
        Ratio to convert ETF B prices to ETF A equivalent (default 1.0).
        For leveraged arb, set to 1/leverage (e.g. 1/3 for 3x ETF).
    kappa : float
        Z-score threshold to enter a trade (default 2.0).
    exit_zscore : float
        Z-score threshold to exit (mean-reversion target) (default 0.5).
    lookback : int
        Rolling window for mean and std of the spread (default 60).
    """

    name: str = "Intraday ETF Arbitrage (6.4)"
    asset_classes: list[AssetClass] = [AssetClass.ETF, AssetClass.INDEX]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        df_a = data.get(self.config.etf_a)
        df_b = data.get(self.config.etf_b)

        if df_a is None or df_b is None:
            return signals
        if len(df_a) < self.config.lookback + 1 or len(df_b) < self.config.lookback + 1:
            return signals

        close_a = df_a["Close"]
        close_b = df_b["Close"]

        # Align the two series by index
        aligned = pd.concat([close_a.rename("A"), close_b.rename("B")], axis=1).dropna()

        if len(aligned) < self.config.lookback + 1:
            return signals

        spread = aligned["A"] - self.config.hedge_ratio * aligned["B"]
        rolling_mean = spread.rolling(self.config.lookback).mean()
        rolling_std = spread.rolling(self.config.lookback).std()

        # Current z-score
        current_std = rolling_std.iloc[-1]
        if np.isnan(current_std) or current_std <= 0:
            return signals

        zscore = (spread.iloc[-1] - rolling_mean.iloc[-1]) / current_std

        if abs(zscore) > self.config.kappa:
            # Spread has deviated significantly
            if zscore > self.config.kappa:
                # Spread is too wide -> sell A, buy B (expect convergence)
                strength = min(
                    1.0, (abs(zscore) - self.config.kappa) / self.config.kappa
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=self.config.etf_a,
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        target_weight=-0.5,
                        metadata={
                            "zscore": float(zscore),
                            "spread": float(spread.iloc[-1]),
                            "rolling_mean": float(rolling_mean.iloc[-1]),
                            "leg": "short_a",
                        },
                    )
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=self.config.etf_b,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        target_weight=0.5 * self.config.hedge_ratio,
                        metadata={
                            "zscore": float(zscore),
                            "spread": float(spread.iloc[-1]),
                            "rolling_mean": float(rolling_mean.iloc[-1]),
                            "leg": "long_b",
                        },
                    )
                )
            else:
                # zscore < -kappa -> spread is too narrow -> buy A, sell B
                strength = min(
                    1.0, (abs(zscore) - self.config.kappa) / self.config.kappa
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=self.config.etf_a,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        target_weight=0.5,
                        metadata={
                            "zscore": float(zscore),
                            "spread": float(spread.iloc[-1]),
                            "rolling_mean": float(rolling_mean.iloc[-1]),
                            "leg": "long_a",
                        },
                    )
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=self.config.etf_b,
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        target_weight=-0.5 * self.config.hedge_ratio,
                        metadata={
                            "zscore": float(zscore),
                            "spread": float(spread.iloc[-1]),
                            "rolling_mean": float(rolling_mean.iloc[-1]),
                            "leg": "short_b",
                        },
                    )
                )

        elif abs(zscore) < self.config.exit_zscore:
            # Spread has reverted -- exit any existing position
            for sym in [self.config.etf_a, self.config.etf_b]:
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=sym,
                        signal_type=SignalType.EXIT,
                        strength=1.0,
                        target_weight=0.0,
                        metadata={
                            "zscore": float(zscore),
                            "reason": "spread_reverted",
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.etf_a, self.config.etf_b],
            timeframe=Timeframe.MINUTE_1,
            lookback_days=max(5, self.config.lookback // 390 + 2),  # ~390 bars/day
        )

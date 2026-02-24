"""Long Risk Reversal / Volatility Skew strategy (Section 7.5).

Trade the volatility skew: buy OTM calls and sell OTM puts when the skew
(put IV - call IV) is historically steep.  Profit when skew normalizes by
compressing toward its historical mean.

The "skew" here measures the implied volatility difference between OTM puts
and OTM calls at matched delta levels (typically 25-delta).  When this skew
is unusually high, puts are expensive relative to calls, and a risk reversal
(long call, short put) captures the reversion.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class VolSkewRiskReversalStrategyConfig(Config):
    symbols: list[str]
    skew_lookback: int = 252
    entry_z: float = 1.5
    exit_z: float = 0.5
    put_delta: float = 0.25
    call_delta: float = 0.25


class VolSkewRiskReversalStrategy(Strategy[VolSkewRiskReversalStrategyConfig]):
    """Long Risk Reversal on Volatility Skew (Section 7.5).

    Measures the put-call IV skew (25-delta put IV minus 25-delta call IV)
    and compares it to a rolling z-score.  When the skew is unusually steep
    (z-score > entry_z), enter a risk reversal (long OTM call, short OTM put).
    When skew normalizes (z-score < exit_z), exit.

    Data expectations:
        kwargs["skew_data"]: dict[str, pd.DataFrame] mapping symbol to a
            DataFrame with columns "put_iv_25d", "call_iv_25d" (and optionally
            "atm_iv") indexed by date.
        OR: kwargs["option_chain"] for live computation.

    Parameters
    ----------
    symbols : list[str]
        Underlying symbols.
    skew_lookback : int
        Rolling window for z-score computation (default 252).
    entry_z : float
        Z-score threshold to enter (default 1.5).
    exit_z : float
        Z-score threshold to exit (default 0.5).
    put_delta : float
        Delta of the OTM put (default 0.25).
    call_delta : float
        Delta of the OTM call (default 0.25).
    """

    name: str = "Vol Skew Risk Reversal (7.5)"
    asset_classes: list[AssetClass] = [AssetClass.VOLATILITY, AssetClass.OPTION]

    def _compute_skew_from_chain(self, option_chain: Any, spot: float) -> float | None:
        """Compute put-call skew from an option chain."""
        if option_chain is None or not hasattr(option_chain, "quotes"):
            return None

        puts = option_chain.puts()
        calls = option_chain.calls()

        if not puts or not calls:
            return None

        # Find ~25-delta put (OTM put, strike below spot)
        otm_puts = [p for p in puts if p.strike < spot and p.implied_vol]
        otm_calls = [c for c in calls if c.strike > spot and c.implied_vol]

        if not otm_puts or not otm_calls:
            return None

        # Target ~5% OTM for 25-delta approximation
        target_put_strike = spot * (1 - 0.05)
        target_call_strike = spot * (1 + 0.05)

        best_put = min(otm_puts, key=lambda p: abs(p.strike - target_put_strike))
        best_call = min(otm_calls, key=lambda c: abs(c.strike - target_call_strike))

        if best_put.implied_vol and best_call.implied_vol:
            return best_put.implied_vol - best_call.implied_vol
        return None

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        skew_data: dict[str, pd.DataFrame] | None = kwargs.get("skew_data")
        option_chain = kwargs.get("option_chain")

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) == 0:
                continue

            spot = float(df["Close"].iloc[-1])
            skew_series: pd.Series | None = None

            if skew_data and symbol in skew_data:
                sdf = skew_data[symbol]
                if "put_iv_25d" in sdf.columns and "call_iv_25d" in sdf.columns:
                    skew_series = sdf["put_iv_25d"] - sdf["call_iv_25d"]

            if skew_series is None and option_chain is not None:
                # Compute current skew from option chain (single observation)
                current_skew = self._compute_skew_from_chain(option_chain, spot)
                if current_skew is not None:
                    # Without historical skew data, use a simple threshold
                    # Typical skew is ~0.03-0.08 for equities
                    if current_skew > 0.08:
                        strength = float(min((current_skew - 0.05) / 0.10, 1.0))
                        signals.append(
                            Signal(
                                timestamp=now,
                                symbol=symbol,
                                signal_type=SignalType.LONG,
                                strength=strength,
                                metadata={
                                    "strategy": "risk_reversal",
                                    "current_skew": float(current_skew),
                                    "spot": spot,
                                },
                            )
                        )
                continue

            if skew_series is None or len(skew_series) < self.config.skew_lookback:
                continue

            # Compute z-score
            rolling_mean = skew_series.rolling(self.config.skew_lookback).mean()
            rolling_std = skew_series.rolling(self.config.skew_lookback).std()

            current_skew = skew_series.iloc[-1]
            mean_val = rolling_mean.iloc[-1]
            std_val = rolling_std.iloc[-1]

            if std_val <= 0 or np.isnan(std_val):
                continue

            z_score = (current_skew - mean_val) / std_val

            # Trade logic
            if z_score > self.config.entry_z:
                # Skew is historically steep: long risk reversal
                # (buy OTM call, sell OTM put)
                strength = float(min((z_score - self.config.entry_z) / 2.0, 1.0))

                call_symbol = f"{symbol}_OTM_CALL_{self.config.call_delta}"
                put_symbol = f"{symbol}_OTM_PUT_{self.config.put_delta}"

                legs = [
                    SignalLeg(
                        symbol=call_symbol,
                        signal_type=SignalType.LONG,
                        ratio=1.0,
                        metadata={"role": "long_call", "delta": self.config.call_delta},
                    ),
                    SignalLeg(
                        symbol=put_symbol,
                        signal_type=SignalType.SHORT,
                        ratio=1.0,
                        metadata={"role": "short_put", "delta": self.config.put_delta},
                    ),
                ]

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        legs=legs,
                        metadata={
                            "strategy": "risk_reversal",
                            "skew": float(current_skew),
                            "skew_z_score": float(z_score),
                            "skew_mean": float(mean_val),
                            "skew_std": float(std_val),
                            "spot": spot,
                        },
                    )
                )
            elif z_score < -self.config.entry_z:
                # Skew is unusually flat/inverted: short risk reversal
                strength = float(min((abs(z_score) - self.config.entry_z) / 2.0, 1.0))

                call_symbol = f"{symbol}_OTM_CALL_{self.config.call_delta}"
                put_symbol = f"{symbol}_OTM_PUT_{self.config.put_delta}"

                legs = [
                    SignalLeg(
                        symbol=call_symbol,
                        signal_type=SignalType.SHORT,
                        ratio=1.0,
                        metadata={
                            "role": "short_call",
                            "delta": self.config.call_delta,
                        },
                    ),
                    SignalLeg(
                        symbol=put_symbol,
                        signal_type=SignalType.LONG,
                        ratio=1.0,
                        metadata={"role": "long_put", "delta": self.config.put_delta},
                    ),
                ]

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        legs=legs,
                        metadata={
                            "strategy": "short_risk_reversal",
                            "skew": float(current_skew),
                            "skew_z_score": float(z_score),
                            "skew_mean": float(mean_val),
                            "skew_std": float(std_val),
                            "spot": spot,
                        },
                    )
                )
            elif abs(z_score) < self.config.exit_z:
                # Skew normalized: exit any existing positions
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.EXIT,
                        strength=0.5,
                        metadata={
                            "reason": "skew_normalized",
                            "skew": float(current_skew),
                            "skew_z_score": float(z_score),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.skew_lookback + 10,
            need_options_chain=True,
            extra={"skew_data": True},
        )

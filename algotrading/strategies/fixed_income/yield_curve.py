"""Yield Curve strategies (Sections 5.12-5.13).

Implements:
- RollingDownYieldCurveStrategy (5.12): Buy bonds from the steepest segments
  of the yield curve to capture price appreciation as bonds "roll down" to
  shorter maturities (assuming a stable curve).
- YieldCurveSpreadStrategy (5.13): Flattener and steepener trades based on
  rate direction expectations, matching dollar durations for hedging.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import computed_field

from algotrading.core.base_config import Config
from algotrading.core.market_data import BondInfo
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class RollingDownYieldCurveStrategyConfig(Config):
    symbols: list[str]
    rolldown_horizon: float = 1.0
    top_n: int = 3
    min_slope: float = 0.001


class RollingDownYieldCurveStrategy(Strategy[RollingDownYieldCurveStrategyConfig]):
    """Rolling Down the Yield Curve (Section 5.12).

    In a positively sloped yield curve, bonds with longer maturities have
    higher yields.  As time passes, a bond's remaining maturity shortens,
    and it "rolls down" to a lower yield / higher price (assuming the curve
    stays constant).

    The strategy identifies the steepest segments of the curve (where the
    yield difference per unit maturity change is largest) and goes long bonds
    in those segments.

    Data expectations:
        kwargs["yield_curve"]: dict[float, float] mapping maturity (years) to yield.
        kwargs["bond_info"]: bond metadata including maturity and duration.

    Parameters
    ----------
    symbols : list[str]
        Bond symbols.
    rolldown_horizon : float
        Time horizon for roll-down in years (default 1.0).
    top_n : int
        Number of bonds to include in the long portfolio (default 3).
    min_slope : float
        Minimum curve slope to consider (default 0.001 = 10 bps per year).
    """

    name: str = "Rolling Down Yield Curve (5.12)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        yield_curve: dict[float, float] | None = kwargs.get("yield_curve")
        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")

        if not yield_curve or not bond_info:
            return signals

        maturities = sorted(yield_curve.keys())
        yields = [yield_curve[m] for m in maturities]

        if len(maturities) < 2:
            return signals

        # Compute roll-down return for each bond
        rolldown_scores: dict[str, float] = {}

        for symbol in self.config.symbols:
            info = bond_info.get(symbol, BondInfo())
            maturity = info.maturity
            duration = info.duration

            if not maturity or not duration:
                continue

            rolled_maturity = maturity - self.config.rolldown_horizon
            if rolled_maturity <= 0:
                continue

            # Interpolate yields
            y_current = float(np.interp(maturity, maturities, yields))
            y_rolled = float(np.interp(rolled_maturity, maturities, yields))

            # Local slope of the curve at this maturity
            slope = (y_current - y_rolled) / self.config.rolldown_horizon

            if slope < self.config.min_slope:
                continue

            # Estimated roll-down return = -duration * (y_rolled - y_current) + yield income
            rolldown_price = -duration * (y_rolled - y_current)
            yield_income = y_current * self.config.rolldown_horizon
            total_return = rolldown_price + yield_income

            rolldown_scores[symbol] = total_return

        if not rolldown_scores:
            return signals

        # Select top N bonds by roll-down return
        sorted_bonds = sorted(rolldown_scores.items(), key=lambda x: x[1], reverse=True)
        top = sorted_bonds[: self.config.top_n]

        weight = 1.0 / len(top)
        max_score = top[0][1]

        for symbol, score in top:
            strength = float(min(score / max(max_score, 0.01), 1.0))
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=max(strength, 0.3),
                    target_weight=weight,
                    metadata={
                        "strategy": "rolling_down",
                        "rolldown_return": float(score),
                        "maturity": float(bond_info[symbol].maturity),
                        "duration": float(bond_info[symbol].duration),
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"yield_curve": True, "bond_info": True},
        )


class YieldCurveSpreadStrategyConfig(Config):
    short_end: str
    long_end: str
    spread_lookback: int = 252
    entry_z: float = 1.5
    exit_z: float = 0.5

    @computed_field
    @property
    def symbols(self) -> list[str]:
        return [self.short_end, self.long_end]


class YieldCurveSpreadStrategy(Strategy[YieldCurveSpreadStrategyConfig]):
    """Yield Curve Spread: Flatteners and Steepeners (Section 5.13).

    Trade the spread between two points on the yield curve:
    - Flattener: expect curve to flatten (short spread) -- typically when
      rates are rising. Short long-end, long short-end.
    - Steepener: expect curve to steepen (long spread) -- typically when
      rates are falling. Long long-end, short short-end.

    Dollar-durations are matched to isolate the curve trade from parallel moves.

    Parameters
    ----------
    symbols : list[str]
        At least two bond symbols.
    short_end : str
        Symbol for the short-maturity bond.
    long_end : str
        Symbol for the long-maturity bond.
    spread_lookback : int
        Window for computing z-score of the spread (default 252).
    entry_z : float
        Z-score threshold to enter (default 1.5).
    exit_z : float
        Z-score threshold to exit (default 0.5).
    """

    name: str = "Yield Curve Spread (5.13)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")

        short_df = data.get(self.config.short_end)
        long_df = data.get(self.config.long_end)

        if short_df is None or long_df is None:
            return signals
        if (
            len(short_df) < self.config.spread_lookback
            or len(long_df) < self.config.spread_lookback
        ):
            return signals

        # Compute yield spread from price data
        # For bonds: yield ~ inverse of price (simplification)
        # Use the price ratio as a proxy for the spread
        short_close = short_df["Close"]
        long_close = long_df["Close"]

        # Align
        common_idx = short_close.index.intersection(long_close.index)
        if len(common_idx) < self.config.spread_lookback:
            return signals

        short_aligned = short_close.loc[common_idx]
        long_aligned = long_close.loc[common_idx]

        # Spread: long-end yield - short-end yield (use price ratio as proxy)
        spread = long_aligned / short_aligned

        # Z-score of the spread
        rolling_mean = spread.rolling(self.config.spread_lookback).mean()
        rolling_std = spread.rolling(self.config.spread_lookback).std()

        current_spread = spread.iloc[-1]
        mean_val = rolling_mean.iloc[-1]
        std_val = rolling_std.iloc[-1]

        if std_val <= 0 or np.isnan(std_val):
            return signals

        z_score = (current_spread - mean_val) / std_val

        # Dollar duration matching
        dd_short = 1.0
        dd_long = 1.0
        if bond_info:
            short_info = bond_info.get(self.config.short_end, BondInfo())
            long_info = bond_info.get(self.config.long_end, BondInfo())
            dd_short = (
                short_info.price * (short_info.duration or 2) / 100
            )
            dd_long = long_info.price * (long_info.duration or 10) / 100

        # Hedge ratio to match dollar durations
        hedge_ratio = dd_long / dd_short if dd_short > 0 else 1.0

        if z_score > self.config.entry_z:
            # Spread is wide: expect flattening -> short long-end, long short-end
            strength = float(min((z_score - self.config.entry_z) / 2.0, 1.0))
            legs = [
                SignalLeg(
                    symbol=self.config.short_end,
                    signal_type=SignalType.LONG,
                    ratio=hedge_ratio,
                    metadata={"role": "short_end"},
                ),
                SignalLeg(
                    symbol=self.config.long_end,
                    signal_type=SignalType.SHORT,
                    ratio=1.0,
                    metadata={"role": "long_end"},
                ),
            ]
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.long_end,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    legs=legs,
                    metadata={
                        "strategy": "flattener",
                        "spread_z": float(z_score),
                        "spread": float(current_spread),
                        "hedge_ratio": float(hedge_ratio),
                    },
                )
            )
        elif z_score < -self.config.entry_z:
            # Spread is narrow: expect steepening -> long long-end, short short-end
            strength = float(min((abs(z_score) - self.config.entry_z) / 2.0, 1.0))
            legs = [
                SignalLeg(
                    symbol=self.config.short_end,
                    signal_type=SignalType.SHORT,
                    ratio=hedge_ratio,
                    metadata={"role": "short_end"},
                ),
                SignalLeg(
                    symbol=self.config.long_end,
                    signal_type=SignalType.LONG,
                    ratio=1.0,
                    metadata={"role": "long_end"},
                ),
            ]
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.long_end,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    legs=legs,
                    metadata={
                        "strategy": "steepener",
                        "spread_z": float(z_score),
                        "spread": float(current_spread),
                        "hedge_ratio": float(hedge_ratio),
                    },
                )
            )
        elif abs(z_score) < self.config.exit_z:
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.long_end,
                    signal_type=SignalType.EXIT,
                    strength=0.5,
                    metadata={
                        "reason": "spread_normalized",
                        "spread_z": float(z_score),
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.short_end, self.config.long_end],
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.spread_lookback + 10,
            extra={"bond_info": True},
        )

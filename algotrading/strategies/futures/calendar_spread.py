"""Calendar spread strategy for futures from '151 Trading Strategies'.

Implements:
- CalendarSpreadStrategy (Section 10.2): Go long the near-month contract and
  short the far-month contract (or vice versa) when the spread deviates from
  its historical mean. Trade based on contango/backwardation expectations.

The calendar spread captures the term structure of futures prices:
  spread = near_price - far_price

In contango (far > near), the spread is negative and tends to widen as
the near contract approaches expiry. In backwardation (near > far), the
spread is positive. The strategy mean-reverts deviations from the
historical average spread.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class CalendarSpreadStrategyConfig(Config):
    symbols: list[str]
    lookback: int = 60
    entry_z: float = 2.0
    exit_z: float = 0.5
    use_log_spread: bool = False
    vol_scale: bool = True


class CalendarSpreadStrategy(Strategy[CalendarSpreadStrategyConfig]):
    """Calendar spread / term structure strategy (Section 10.2).

    Constructs a spread between near-month and far-month futures contracts
    on the same underlying. When the spread z-score exceeds entry thresholds,
    enter a mean-reversion trade:

    - If spread z-score > entry_z (spread too wide vs history):
      Short near, long far (expect contango to narrow).
    - If spread z-score < -entry_z (spread too narrow / inverted vs history):
      Long near, short far (expect backwardation to narrow).
    - Exit when z-score reverts to within exit_z of zero.

    Parameters
    ----------
    symbols : list[str]
        Exactly two symbols: [near_month_future, far_month_future].
    lookback : int
        Rolling window for spread mean and std (default 60).
    entry_z : float
        Z-score threshold to enter a spread trade (default 2.0).
    exit_z : float
        Z-score threshold to exit a spread trade (default 0.5).
    use_log_spread : bool
        If True, use log(near/far) instead of near - far (default False).
    vol_scale : bool
        If True, scale position size inversely with spread volatility (default True).
    """

    name: str = "Calendar Spread (10.2)"
    asset_classes: list[AssetClass] = [AssetClass.FUTURE]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        if len(self.config.symbols) < 2:
            return signals

        near_sym = self.config.symbols[0]
        far_sym = self.config.symbols[1]

        near_df = data.get(near_sym)
        far_df = data.get(far_sym)

        if near_df is None or far_df is None:
            return signals

        # Align on common dates
        near_close = near_df["Close"]
        far_close = far_df["Close"]
        aligned = pd.concat(
            [near_close, far_close], axis=1, keys=["near", "far"]
        ).dropna()

        if len(aligned) < self.config.lookback + 5:
            return signals

        # Compute spread
        if self.config.use_log_spread:
            spread = np.log(aligned["near"] / aligned["far"])
        else:
            spread = aligned["near"] - aligned["far"]

        # Rolling z-score of spread
        spread_mean = spread.rolling(self.config.lookback).mean()
        spread_std = spread.rolling(self.config.lookback).std()

        # Avoid division by zero
        current_std = spread_std.iloc[-1]
        if current_std == 0 or np.isnan(current_std):
            return signals

        current_z = (spread.iloc[-1] - spread_mean.iloc[-1]) / current_std

        # Determine term structure state
        current_spread = spread.iloc[-1]
        is_contango = current_spread < 0  # far > near

        # Volatility-based position scaling
        if self.config.vol_scale and current_std > 0:
            # Inverse vol scaling: lower vol = larger position
            median_std = spread_std.median()
            if median_std > 0 and not np.isnan(median_std):
                vol_scalar = float(np.clip(median_std / current_std, 0.25, 2.0))
            else:
                vol_scalar = 1.0
        else:
            vol_scalar = 1.0

        strength = float(np.clip(abs(current_z) / (self.config.entry_z * 2), 0.0, 1.0))

        if current_z > self.config.entry_z:
            # Spread is too wide relative to history -> expect mean reversion
            # Short near, long far
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=near_sym,
                    signal_type=SignalType.SHORT,
                    strength=strength * vol_scalar,
                    target_weight=-0.5 * vol_scalar,
                    metadata={
                        "spread_z_score": float(current_z),
                        "spread_value": float(current_spread),
                        "spread_mean": float(spread_mean.iloc[-1]),
                        "spread_std": float(current_std),
                        "term_structure": "contango"
                        if is_contango
                        else "backwardation",
                        "leg": "short_near",
                        "strategy_section": "10.2",
                    },
                    legs=[
                        SignalLeg(
                            symbol=near_sym, signal_type=SignalType.SHORT, ratio=1.0
                        ),
                        SignalLeg(
                            symbol=far_sym, signal_type=SignalType.LONG, ratio=1.0
                        ),
                    ],
                )
            )
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=far_sym,
                    signal_type=SignalType.LONG,
                    strength=strength * vol_scalar,
                    target_weight=0.5 * vol_scalar,
                    metadata={
                        "spread_z_score": float(current_z),
                        "leg": "long_far",
                        "strategy_section": "10.2",
                    },
                )
            )

        elif current_z < -self.config.entry_z:
            # Spread is too narrow / inverted -> expect mean reversion
            # Long near, short far
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=near_sym,
                    signal_type=SignalType.LONG,
                    strength=strength * vol_scalar,
                    target_weight=0.5 * vol_scalar,
                    metadata={
                        "spread_z_score": float(current_z),
                        "spread_value": float(current_spread),
                        "spread_mean": float(spread_mean.iloc[-1]),
                        "spread_std": float(current_std),
                        "term_structure": "contango"
                        if is_contango
                        else "backwardation",
                        "leg": "long_near",
                        "strategy_section": "10.2",
                    },
                    legs=[
                        SignalLeg(
                            symbol=near_sym, signal_type=SignalType.LONG, ratio=1.0
                        ),
                        SignalLeg(
                            symbol=far_sym, signal_type=SignalType.SHORT, ratio=1.0
                        ),
                    ],
                )
            )
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=far_sym,
                    signal_type=SignalType.SHORT,
                    strength=strength * vol_scalar,
                    target_weight=-0.5 * vol_scalar,
                    metadata={
                        "spread_z_score": float(current_z),
                        "leg": "short_far",
                        "strategy_section": "10.2",
                    },
                )
            )

        elif abs(current_z) < self.config.exit_z:
            # Spread has reverted: exit any existing position
            for sym in [near_sym, far_sym]:
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=sym,
                        signal_type=SignalType.EXIT,
                        strength=0.0,
                        target_weight=0.0,
                        metadata={
                            "spread_z_score": float(current_z),
                            "exit_reason": "mean_reversion_complete",
                            "strategy_section": "10.2",
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.lookback + 30,
        )

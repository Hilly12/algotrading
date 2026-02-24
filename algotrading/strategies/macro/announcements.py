"""Trading on Economic Announcements strategy (Section 19.5).

Position before and/or after major economic data releases (NFP, CPI, FOMC,
GDP, retail sales, etc.).  The strategy uses historical patterns of asset
price reactions to specific releases, combined with the surprise component
(actual vs. consensus) to generate directional signals.

Pre-announcement: position based on expected surprise direction.
Post-announcement: trade the drift or reversal after the release.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.market_data import Announcement
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class EconomicAnnouncementStrategyConfig(Config):
    symbols: list[str]
    announcements_config: dict[str, dict[str, float]] | None = None
    pre_position_hours: float = 2.0
    post_hold_hours: float = 24.0
    surprise_threshold: float = 1.0


class EconomicAnnouncementStrategy(Strategy[EconomicAnnouncementStrategyConfig]):
    """Trading on Economic Announcements (Section 19.5).

    Two modes:
    1. Pre-announcement positioning: Build a position before the release
       based on (a) seasonal patterns and (b) positioning indicators.
    2. Post-announcement drift: After the release, if there is a significant
       surprise (actual - consensus), trade in the direction of the drift
       that historically follows similar surprises.

    Data expectations:
        kwargs["announcements"]: list[dict] with each dict having:
            "name" (str): e.g., "NFP", "CPI", "FOMC", "GDP".
            "release_time" (datetime): scheduled release time.
            "consensus" (float): market consensus forecast.
            "actual" (float | None): actual value (None if not yet released).
            "prior" (float): previous period's value.
        kwargs["announcement_history"]: dict[str, pd.DataFrame] mapping
            announcement name to historical data with "surprise", "asset_return"
            columns for learning the drift pattern.

    Parameters
    ----------
    symbols : list[str]
        Assets to trade around announcements.
    announcements_config : dict[str, dict]
        Per-announcement config: {"NFP": {"direction": 1, "sensitivity": 0.5}, ...}
        direction: 1 means positive surprise -> long, -1 means positive surprise -> short.
        sensitivity: how strongly to react.
    pre_position_hours : float
        Hours before announcement to enter pre-position (default 2.0).
    post_hold_hours : float
        Hours after announcement to hold post-announcement position (default 24.0).
    surprise_threshold : float
        Minimum surprise (in std dev) to trigger post-announcement signal (default 1.0).
    """

    name: str = "Economic Announcements (19.5)"
    asset_classes: list[AssetClass] = [
        AssetClass.BOND,
        AssetClass.FOREX,
        AssetClass.ETF,
        AssetClass.FUTURE,
    ]

    # Default sensitivities for major announcements
    DEFAULT_CONFIG: dict[str, dict[str, float]] = {
        "NFP": {"direction": 1.0, "sensitivity": 0.8},  # risk-on if strong
        "CPI": {"direction": -1.0, "sensitivity": 0.7},  # bonds sell off if high
        "FOMC": {"direction": -1.0, "sensitivity": 0.9},  # hawkish = risk-off
        "GDP": {"direction": 1.0, "sensitivity": 0.6},
        "RETAIL_SALES": {"direction": 1.0, "sensitivity": 0.5},
        "ISM_PMI": {"direction": 1.0, "sensitivity": 0.6},
        "UNEMPLOYMENT": {"direction": -1.0, "sensitivity": 0.7},
    }

    def _compute_surprise_zscore(
        self, actual: float, consensus: float, history_df: pd.DataFrame | None
    ) -> float:
        """Compute the standardized surprise (z-score)."""
        surprise = actual - consensus

        if history_df is not None and "surprise" in history_df.columns:
            hist_surprises = history_df["surprise"].dropna()
            if len(hist_surprises) >= 10:
                std = hist_surprises.std()
                if std > 0:
                    return float(surprise / std)

        # Fallback: normalize by consensus
        if abs(consensus) > 0:
            return float(surprise / abs(consensus) * 10)  # rough scaling
        return float(np.sign(surprise) * 2.0)

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        announcements: list[Announcement] | None = kwargs.get("announcements")
        announcement_history: dict[str, pd.DataFrame] | None = kwargs.get(
            "announcement_history"
        )

        if not announcements:
            return signals

        for ann in announcements:
            ann_name = (ann.name or "").upper()
            release_time = ann.release_time
            consensus = ann.consensus
            actual = ann.actual
            prior = ann.prior

            ann_config = self.config.announcements_config or self.DEFAULT_CONFIG
            config = ann_config.get(ann_name, {})
            direction = config.get("direction", 1.0)
            sensitivity = config.get("sensitivity", 0.5)

            if release_time is None or consensus is None:
                continue

            # Determine if we are pre or post announcement
            time_to_release = (release_time - now).total_seconds() / 3600.0
            is_pre = 0 < time_to_release <= self.config.pre_position_hours
            is_post = actual is not None and time_to_release <= 0

            if is_pre:
                # Pre-announcement positioning
                # Use prior vs consensus to estimate direction
                if prior is not None:
                    expected_change = consensus - prior
                    if abs(expected_change) > 0:
                        pre_direction = np.sign(expected_change) * direction
                    else:
                        pre_direction = 0
                else:
                    pre_direction = 0

                if pre_direction == 0:
                    continue

                strength = float(sensitivity * 0.5)  # Conservative pre-positioning

                for symbol in self.config.symbols:
                    signal_type = (
                        SignalType.LONG if pre_direction > 0 else SignalType.SHORT
                    )
                    weight = 1.0 / len(self.config.symbols) * 0.5  # half-size pre

                    signals.append(
                        Signal(
                            timestamp=now,
                            symbol=symbol,
                            signal_type=signal_type,
                            strength=strength,
                            target_weight=weight
                            if signal_type == SignalType.LONG
                            else -weight,
                            metadata={
                                "strategy": "pre_announcement",
                                "announcement": ann_name,
                                "time_to_release_hours": float(time_to_release),
                                "consensus": float(consensus),
                            },
                        )
                    )

            elif is_post:
                # Post-announcement: trade the surprise
                history_df = None
                if announcement_history and ann_name in announcement_history:
                    history_df = announcement_history[ann_name]

                surprise_z = self._compute_surprise_zscore(
                    actual, consensus, history_df
                )

                if abs(surprise_z) < self.config.surprise_threshold:
                    continue

                # Trade in the direction of the surprise * asset sensitivity
                trade_direction = np.sign(surprise_z) * direction
                strength = float(min(abs(surprise_z) * sensitivity / 3.0, 1.0))

                for symbol in self.config.symbols:
                    signal_type = (
                        SignalType.LONG if trade_direction > 0 else SignalType.SHORT
                    )
                    weight = 1.0 / len(self.config.symbols)

                    signals.append(
                        Signal(
                            timestamp=now,
                            symbol=symbol,
                            signal_type=signal_type,
                            strength=strength,
                            target_weight=weight
                            if signal_type == SignalType.LONG
                            else -weight,
                            metadata={
                                "strategy": "post_announcement",
                                "announcement": ann_name,
                                "actual": float(actual),
                                "consensus": float(consensus),
                                "surprise_z": float(surprise_z),
                            },
                        )
                    )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.HOUR_1,
            lookback_days=30,
            extra={"announcements": True, "announcement_history": True},
        )

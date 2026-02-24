"""Contrarian / mean-reversion strategies for futures from '151 Trading Strategies'.

Implements:
- ContrarianStrategy (Section 10.3): Buy after N consecutive down days, sell after
  N consecutive up days. Classic short-term mean-reversion in futures markets.
- MarketActivityContrarianStrategy (Section 10.3.1): Extends contrarian logic by
  factoring in volume changes. Trade more aggressively when volume confirms the
  reversal signal (e.g., high volume on down days followed by declining volume
  suggests selling exhaustion).
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.volatility import atr

# ---------------------------------------------------------------------------
# Section 10.3 -- Contrarian / Mean-Reversion
# ---------------------------------------------------------------------------


class ContrarianStrategyConfig(Config):
    symbols: list[str]
    consecutive_days: int = 3
    max_consecutive: int = 7
    vol_window: int = 14
    exit_days: int = 5
    use_close_to_close: bool = True


class ContrarianStrategy(Strategy[ContrarianStrategyConfig]):
    """Contrarian mean-reversion strategy for futures (Section 10.3).

    After N consecutive down days (close < previous close), buy the futures
    contract expecting a short-term bounce. After N consecutive up days,
    sell expecting a pullback.

    Signal strength increases with the number of consecutive days beyond
    the minimum threshold, and is further scaled by the magnitude of the
    cumulative move relative to recent volatility.

    Parameters
    ----------
    symbols : list[str]
        Futures symbols to trade.
    consecutive_days : int
        Minimum consecutive up/down days to trigger a signal (default 3).
    max_consecutive : int
        Cap for strength scaling (default 7).
    vol_window : int
        ATR window for normalizing the magnitude of the move (default 14).
    exit_days : int
        Number of days to hold the contrarian position before exiting (default 5).
    use_close_to_close : bool
        If True, use close-to-close changes. If False, use intraday (open-to-close) (default True).
    """

    name: str = "Contrarian Mean-Reversion (10.3)"
    asset_classes: list[AssetClass] = [AssetClass.FUTURE]

    def _count_consecutive(self, changes: pd.Series) -> tuple[int, float]:
        """Count consecutive positive or negative changes at the end of the series.

        Returns (count, cumulative_change):
            count > 0 means consecutive up days
            count < 0 means consecutive down days
        """
        if len(changes) == 0:
            return 0, 0.0

        values = changes.values
        if np.isnan(values[-1]):
            return 0, 0.0

        direction = 1 if values[-1] > 0 else -1
        count = 0
        cumulative = 0.0

        for i in range(len(values) - 1, -1, -1):
            if np.isnan(values[i]):
                break
            if (values[i] > 0 and direction > 0) or (values[i] < 0 and direction < 0):
                count += 1
                cumulative += values[i]
            else:
                break

        return count * direction, cumulative

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if (
                df is None
                or len(df) < self.config.vol_window + self.config.consecutive_days + 5
            ):
                continue

            # Compute daily changes
            if self.config.use_close_to_close:
                changes = df["Close"].diff()
            else:
                changes = df["Close"] - df["Open"]

            # Count consecutive direction at the tail
            consec_count, cumulative_move = self._count_consecutive(changes.dropna())

            # ATR for magnitude normalization
            current_atr = atr(
                df["High"], df["Low"], df["Close"], self.config.vol_window
            ).iloc[-1]
            if current_atr == 0 or np.isnan(current_atr):
                continue

            abs_count = abs(consec_count)

            if abs_count < self.config.consecutive_days:
                continue

            # Strength: scales from consecutive_days up to max_consecutive
            base_strength = (abs_count - self.config.consecutive_days + 1) / (
                self.config.max_consecutive - self.config.consecutive_days + 1
            )
            # Magnitude component: how large is the move relative to ATR
            magnitude_factor = min(
                abs(cumulative_move) / (current_atr * abs_count), 2.0
            )
            strength = float(
                np.clip(base_strength * (0.5 + 0.5 * magnitude_factor), 0.0, 1.0)
            )

            current_price = df["Close"].iloc[-1]

            if consec_count < 0:
                # N consecutive down days -> contrarian BUY
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        target_weight=strength * 0.5,  # scale position with conviction
                        metadata={
                            "consecutive_down_days": abs_count,
                            "cumulative_move": float(cumulative_move),
                            "atr": float(current_atr),
                            "magnitude_atr_ratio": float(
                                abs(cumulative_move) / current_atr
                            ),
                            "strategy_section": "10.3",
                        },
                        stop_loss=current_price - 2.0 * current_atr,
                        take_profit=current_price + 1.5 * current_atr,
                    )
                )

            elif consec_count > 0:
                # N consecutive up days -> contrarian SELL
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        target_weight=-strength * 0.5,
                        metadata={
                            "consecutive_up_days": abs_count,
                            "cumulative_move": float(cumulative_move),
                            "atr": float(current_atr),
                            "magnitude_atr_ratio": float(
                                abs(cumulative_move) / current_atr
                            ),
                            "strategy_section": "10.3",
                        },
                        stop_loss=current_price + 2.0 * current_atr,
                        take_profit=current_price - 1.5 * current_atr,
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.vol_window + self.config.max_consecutive + 30,
        )


# ---------------------------------------------------------------------------
# Section 10.3.1 -- Market Activity Contrarian
# ---------------------------------------------------------------------------


class MarketActivityContrarianStrategyConfig(Config):
    symbols: list[str]
    consecutive_days: int = 3
    vol_window: int = 14
    volume_lookback: int = 20
    volume_exhaustion_threshold: float = 0.8
    volume_surge_threshold: float = 1.5


class MarketActivityContrarianStrategy(
    Strategy[MarketActivityContrarianStrategyConfig]
):
    """Market-activity-enhanced contrarian strategy (Section 10.3.1).

    Extends the basic contrarian strategy by incorporating volume dynamics.
    The core insight is that volume patterns help confirm whether a
    short-term move is exhausting:

    - For a buy signal (after consecutive down days):
      * High volume on initial down days followed by declining volume
        suggests selling exhaustion -> STRONGER signal.
      * Increasing volume on down days suggests panic / trend continuation
        -> WEAKER signal.

    - For a sell signal (after consecutive up days):
      * Declining volume on up days suggests buying exhaustion -> STRONGER.
      * Increasing volume on up days suggests momentum -> WEAKER.

    Parameters
    ----------
    symbols : list[str]
        Futures symbols to trade.
    consecutive_days : int
        Minimum consecutive up/down days to trigger (default 3).
    vol_window : int
        ATR window for price normalization (default 14).
    volume_lookback : int
        Window for average volume calculation (default 20).
    volume_exhaustion_threshold : float
        Ratio of recent volume to average below which exhaustion is confirmed (default 0.8).
    volume_surge_threshold : float
        Ratio above which volume is considered a surge (default 1.5).
    """

    name: str = "Market Activity Contrarian (10.3.1)"
    asset_classes: list[AssetClass] = [AssetClass.FUTURE]

    def _analyze_volume_pattern(
        self, volume: pd.Series, changes: pd.Series, n_days: int
    ) -> tuple[float, str]:
        """Analyze volume pattern over the last n consecutive-direction days.

        Returns (volume_score, pattern_description):
            volume_score > 1.0 means volume confirms reversal (exhaustion)
            volume_score < 1.0 means volume warns against reversal (momentum)
        """
        if n_days < 2 or len(volume) < n_days:
            return 1.0, "insufficient_data"

        recent_vol = volume.iloc[-n_days:].values

        # Check if volume is declining over the consecutive days
        # Use linear regression slope on volume
        x = np.arange(n_days, dtype=float)
        if np.std(recent_vol) == 0:
            return 1.0, "flat_volume"

        vol_slope = np.polyfit(x, recent_vol, 1)[0]
        avg_vol = np.mean(recent_vol)

        # Normalized slope: negative means declining volume
        norm_slope = vol_slope / avg_vol if avg_vol > 0 else 0.0

        # Average volume over the lookback period (before the consecutive days)
        if len(volume) > n_days + self.config.volume_lookback:
            historical_avg_vol = volume.iloc[
                -(n_days + self.config.volume_lookback) : -n_days
            ].mean()
        else:
            historical_avg_vol = volume.mean()

        # Volume ratio: how does the most recent day compare to historical average
        latest_vol_ratio = (
            volume.iloc[-1] / historical_avg_vol if historical_avg_vol > 0 else 1.0
        )

        if (
            norm_slope < 0
            and latest_vol_ratio < self.config.volume_exhaustion_threshold
        ):
            # Declining volume, latest volume below average -> exhaustion
            score = 1.0 + abs(norm_slope) * 2.0
            pattern = "exhaustion"
        elif norm_slope > 0 and latest_vol_ratio > self.config.volume_surge_threshold:
            # Increasing volume, latest above average -> momentum (no reversal)
            score = max(0.2, 1.0 - norm_slope * 2.0)
            pattern = "momentum_continuation"
        elif norm_slope < 0:
            # Declining volume but not below threshold
            score = 1.0 + abs(norm_slope)
            pattern = "declining_volume"
        else:
            # Rising volume but not a surge
            score = max(0.5, 1.0 - norm_slope)
            pattern = "rising_volume"

        return float(np.clip(score, 0.1, 2.0)), pattern

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if (
                df is None
                or len(df)
                < self.config.volume_lookback + self.config.consecutive_days + 10
            ):
                continue

            changes = df["Close"].diff()
            volume = df["Volume"]

            # Count consecutive direction at the tail
            values = changes.dropna().values
            if len(values) == 0 or np.isnan(values[-1]):
                continue

            direction = 1 if values[-1] > 0 else -1
            count = 0
            for i in range(len(values) - 1, -1, -1):
                if np.isnan(values[i]):
                    break
                if (values[i] > 0 and direction > 0) or (
                    values[i] < 0 and direction < 0
                ):
                    count += 1
                else:
                    break

            if count < self.config.consecutive_days:
                continue

            # Analyze volume pattern
            volume_score, volume_pattern = self._analyze_volume_pattern(
                volume, changes, count
            )

            # ATR normalization
            current_atr = atr(
                df["High"], df["Low"], df["Close"], self.config.vol_window
            ).iloc[-1]
            if current_atr == 0 or np.isnan(current_atr):
                continue

            # Base strength from consecutive count
            base_strength = min(count / (self.config.consecutive_days + 4), 1.0)

            # Adjust strength by volume pattern
            adjusted_strength = float(np.clip(base_strength * volume_score, 0.0, 1.0))

            current_price = df["Close"].iloc[-1]

            # Average volume for metadata
            avg_volume = volume.rolling(self.config.volume_lookback).mean().iloc[-1]
            latest_vol_ratio = volume.iloc[-1] / avg_volume if avg_volume > 0 else 1.0

            if direction < 0:
                # Consecutive down days -> contrarian BUY
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=adjusted_strength,
                        target_weight=adjusted_strength * 0.5,
                        metadata={
                            "consecutive_down_days": count,
                            "volume_pattern": volume_pattern,
                            "volume_score": float(volume_score),
                            "latest_volume_ratio": float(latest_vol_ratio),
                            "atr": float(current_atr),
                            "strategy_section": "10.3.1",
                        },
                        stop_loss=current_price - 2.0 * current_atr,
                        take_profit=current_price + 1.5 * current_atr * volume_score,
                    )
                )

            else:
                # Consecutive up days -> contrarian SELL
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=adjusted_strength,
                        target_weight=-adjusted_strength * 0.5,
                        metadata={
                            "consecutive_up_days": count,
                            "volume_pattern": volume_pattern,
                            "volume_score": float(volume_score),
                            "latest_volume_ratio": float(latest_vol_ratio),
                            "atr": float(current_atr),
                            "strategy_section": "10.3.1",
                        },
                        stop_loss=current_price + 2.0 * current_atr,
                        take_profit=current_price - 1.5 * current_atr * volume_score,
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.volume_lookback
            + self.config.consecutive_days
            + 30,
        )

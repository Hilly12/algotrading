"""Moving-average crossover strategies from '151 Trading Strategies'.

Implements:
- SingleMAStrategy (Section 3.11): Buy when price > SMA, sell when price < SMA.
- TwoMAStrategy (Section 3.12): Golden cross / death cross (fast MA vs slow MA).
- ThreeMAStrategy (Section 3.13): Short / medium / long MA alignment.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.moving_averages import ema, sma

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _compute_ma(series: pd.Series, window: int, ma_type: str) -> pd.Series:
    """Compute a moving average of the requested type."""
    if ma_type == "ema":
        return ema(series, span=window)
    return sma(series, window=window)


# ---------------------------------------------------------------------------
# Section 3.11 -- Single Moving Average
# ---------------------------------------------------------------------------


class SingleMAStrategyConfig(Config):
    symbols: list[str]
    window: int = 200
    ma_type: str = "sma"
    buffer_pct: float = 0.0


class SingleMAStrategy(Strategy[SingleMAStrategyConfig]):
    """Single moving-average strategy (Section 3.11).

    Buy (go long) when the price is above its simple moving average.
    Sell (go short) when the price is below.

    Parameters
    ----------
    symbols : list[str]
    window : int
        MA lookback period in bars (default 200).
    ma_type : str
        "sma" or "ema" (default "sma").
    buffer_pct : float
        Percentage buffer around the MA to avoid whipsaws (default 0.0).
        When non-zero, the price must exceed the MA by this fraction before
        a signal fires.
    """

    name: str = "Single MA (3.11)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.window + 2:
                continue

            close = df["Close"]
            ma = _compute_ma(close, self.config.window, self.config.ma_type)

            if ma.iloc[-1] is None or np.isnan(ma.iloc[-1]):
                continue

            current_price = float(close.iloc[-1])
            current_ma = float(ma.iloc[-1])
            prev_price = float(close.iloc[-2])
            prev_ma = float(ma.iloc[-2])

            upper = current_ma * (1.0 + self.config.buffer_pct)
            lower = current_ma * (1.0 - self.config.buffer_pct)

            # Detect crossover (not just position relative to MA)
            was_above = prev_price > prev_ma * (1.0 + self.config.buffer_pct)
            was_below = prev_price < prev_ma * (1.0 - self.config.buffer_pct)
            is_above = current_price > upper
            is_below = current_price < lower

            if is_above and not was_above:
                # Bullish crossover
                distance = (current_price - upper) / current_ma
                strength = min(distance * 10, 1.0)  # scale
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=max(strength, 0.1),
                        metadata={"price": current_price, "ma": current_ma},
                    )
                )
            elif is_below and not was_below:
                # Bearish crossover
                distance = (lower - current_price) / current_ma
                strength = min(distance * 10, 1.0)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=max(strength, 0.1),
                        metadata={"price": current_price, "ma": current_ma},
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.window + 30,
        )


# ---------------------------------------------------------------------------
# Section 3.12 -- Two Moving Averages (Golden Cross / Death Cross)
# ---------------------------------------------------------------------------


class TwoMAStrategyConfig(Config):
    symbols: list[str]
    fast_window: int = 50
    slow_window: int = 200
    ma_type: str = "sma"


class TwoMAStrategy(Strategy[TwoMAStrategyConfig]):
    """Two moving-average crossover strategy (Section 3.12).

    Buy on the *golden cross* (fast MA crosses above slow MA).
    Sell on the *death cross* (fast MA crosses below slow MA).

    Parameters
    ----------
    symbols : list[str]
    fast_window : int
        Fast MA period (default 50).
    slow_window : int
        Slow MA period (default 200).
    ma_type : str
        "sma" or "ema" (default "sma").
    """

    name: str = "Two MA Crossover (3.12)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.slow_window + 2:
                continue

            close = df["Close"]
            fast_ma = _compute_ma(close, self.config.fast_window, self.config.ma_type)
            slow_ma = _compute_ma(close, self.config.slow_window, self.config.ma_type)

            if (
                np.isnan(fast_ma.iloc[-1])
                or np.isnan(slow_ma.iloc[-1])
                or np.isnan(fast_ma.iloc[-2])
                or np.isnan(slow_ma.iloc[-2])
            ):
                continue

            cur_fast = float(fast_ma.iloc[-1])
            cur_slow = float(slow_ma.iloc[-1])
            prev_fast = float(fast_ma.iloc[-2])
            prev_slow = float(slow_ma.iloc[-2])

            # Golden cross
            if cur_fast > cur_slow and prev_fast <= prev_slow:
                spread = (cur_fast - cur_slow) / cur_slow
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(spread * 20, 1.0),
                        metadata={
                            "fast_ma": cur_fast,
                            "slow_ma": cur_slow,
                            "crossover": "golden",
                        },
                    )
                )
            # Death cross
            elif cur_fast < cur_slow and prev_fast >= prev_slow:
                spread = (cur_slow - cur_fast) / cur_slow
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(spread * 20, 1.0),
                        metadata={
                            "fast_ma": cur_fast,
                            "slow_ma": cur_slow,
                            "crossover": "death",
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.slow_window + 30,
        )


# ---------------------------------------------------------------------------
# Section 3.13 -- Three Moving Averages
# ---------------------------------------------------------------------------


class ThreeMAStrategyConfig(Config):
    symbols: list[str]
    short_window: int = 10
    medium_window: int = 50
    long_window: int = 200
    ma_type: str = "ema"


class ThreeMAStrategy(Strategy[ThreeMAStrategyConfig]):
    """Three moving-average alignment strategy (Section 3.13).

    Buy when short MA > medium MA > long MA (strong uptrend).
    Sell when short MA < medium MA < long MA (strong downtrend).
    Exit when alignment breaks (MAs become interleaved).

    Parameters
    ----------
    symbols : list[str]
    short_window : int
        Short MA period (default 10).
    medium_window : int
        Medium MA period (default 50).
    long_window : int
        Long MA period (default 200).
    ma_type : str
        "sma" or "ema" (default "ema").
    """

    name: str = "Three MA Alignment (3.13)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.long_window + 2:
                continue

            close = df["Close"]
            short_ma = _compute_ma(close, self.config.short_window, self.config.ma_type)
            medium_ma = _compute_ma(
                close, self.config.medium_window, self.config.ma_type
            )
            long_ma = _compute_ma(close, self.config.long_window, self.config.ma_type)

            vals = [short_ma.iloc[-1], medium_ma.iloc[-1], long_ma.iloc[-1]]
            prev_vals = [short_ma.iloc[-2], medium_ma.iloc[-2], long_ma.iloc[-2]]

            if any(np.isnan(v) for v in vals + prev_vals):
                continue

            s, m, lg = [float(v) for v in vals]
            ps, pm, plg = [float(v) for v in prev_vals]

            bullish = s > m > lg
            prev_bullish = ps > pm > plg
            bearish = s < m < lg
            prev_bearish = ps < pm < plg

            if bullish and not prev_bullish:
                # Alignment just formed -- buy
                spread = (s - lg) / lg
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(spread * 10, 1.0),
                        metadata={
                            "short_ma": s,
                            "medium_ma": m,
                            "long_ma": lg,
                            "alignment": "bullish",
                        },
                    )
                )
            elif bearish and not prev_bearish:
                spread = (lg - s) / lg
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(spread * 10, 1.0),
                        metadata={
                            "short_ma": s,
                            "medium_ma": m,
                            "long_ma": lg,
                            "alignment": "bearish",
                        },
                    )
                )
            elif (not bullish and not bearish) and (prev_bullish or prev_bearish):
                # Alignment broke -- exit
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.EXIT,
                        strength=0.0,
                        metadata={
                            "short_ma": s,
                            "medium_ma": m,
                            "long_ma": lg,
                            "alignment": "mixed",
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.long_window + 30,
        )

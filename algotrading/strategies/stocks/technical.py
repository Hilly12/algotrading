"""Technical / price-pattern strategies from '151 Trading Strategies'.

Implements:
- SupportResistanceStrategy (Section 3.14): Trade bounces off rolling
  support / resistance levels.
- ChannelBreakoutStrategy (Section 3.15): Donchian channel breakout.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe

# ---------------------------------------------------------------------------
# Section 3.14 -- Support / Resistance
# ---------------------------------------------------------------------------


class SupportResistanceStrategyConfig(Config):
    symbols: list[str]
    lookback: int = 20
    mode: str = "bounce"
    proximity_pct: float = 0.02
    confirmation_bars: int = 1


class SupportResistanceStrategy(Strategy[SupportResistanceStrategyConfig]):
    """Support and resistance strategy (Section 3.14).

    Identify support (rolling minimum of lows) and resistance (rolling maximum
    of highs).  Buy when price bounces off support; sell when price is rejected
    at resistance.

    The strategy combines two approaches:
    1. *Bounce*: price touches the level then reverses (mean-reversion mode).
    2. *Breakout*: price breaks through the level (trend-following mode).
    The *mode* parameter selects which behaviour to trade.

    Parameters
    ----------
    symbols : list[str]
    lookback : int
        Rolling window for support/resistance calculation (default 20).
    mode : str
        "bounce" -- buy at support, sell at resistance (default).
        "breakout" -- buy above resistance, sell below support.
    proximity_pct : float
        How close (as fraction of price) the price must be to a level to trigger
        a bounce signal (default 0.02, i.e. 2%).
    confirmation_bars : int
        Number of bars to confirm a bounce/breakout (default 1).
    """

    name: str = "Support / Resistance (3.14)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if (
                df is None
                or len(df) < self.config.lookback + self.config.confirmation_bars + 1
            ):
                continue

            high = df["High"]
            low = df["Low"]
            close = df["Close"]

            resistance = high.rolling(self.config.lookback).max()
            support = low.rolling(self.config.lookback).min()

            cur_close = float(close.iloc[-1])
            cur_support = float(support.iloc[-1])
            cur_resistance = float(resistance.iloc[-1])

            if np.isnan(cur_support) or np.isnan(cur_resistance):
                continue

            price_range = cur_resistance - cur_support
            if price_range <= 0:
                continue

            dist_to_support = (cur_close - cur_support) / cur_close
            dist_to_resistance = (cur_resistance - cur_close) / cur_close

            if self.config.mode == "bounce":
                # Near support => buy signal
                if dist_to_support <= self.config.proximity_pct:
                    # Confirm: price has started to move back up
                    confirmed = all(
                        float(close.iloc[-(i + 1)]) >= float(close.iloc[-(i + 2)])
                        for i in range(self.config.confirmation_bars)
                    )
                    if confirmed:
                        strength = 1.0 - dist_to_support / self.config.proximity_pct
                        signals.append(
                            Signal(
                                timestamp=now,
                                symbol=symbol,
                                signal_type=SignalType.LONG,
                                strength=min(strength, 1.0),
                                stop_loss=cur_support * 0.99,
                                take_profit=cur_resistance,
                                metadata={
                                    "support": cur_support,
                                    "resistance": cur_resistance,
                                    "mode": "bounce",
                                },
                            )
                        )

                # Near resistance => sell signal
                elif dist_to_resistance <= self.config.proximity_pct:
                    confirmed = all(
                        float(close.iloc[-(i + 1)]) <= float(close.iloc[-(i + 2)])
                        for i in range(self.config.confirmation_bars)
                    )
                    if confirmed:
                        strength = 1.0 - dist_to_resistance / self.config.proximity_pct
                        signals.append(
                            Signal(
                                timestamp=now,
                                symbol=symbol,
                                signal_type=SignalType.SHORT,
                                strength=min(strength, 1.0),
                                stop_loss=cur_resistance * 1.01,
                                take_profit=cur_support,
                                metadata={
                                    "support": cur_support,
                                    "resistance": cur_resistance,
                                    "mode": "bounce",
                                },
                            )
                        )

            elif self.config.mode == "breakout":
                prev_close = float(close.iloc[-2])
                prev_resistance = float(resistance.iloc[-2])
                prev_support = float(support.iloc[-2])

                # Breakout above resistance
                if cur_close > cur_resistance and prev_close <= prev_resistance:
                    strength = min((cur_close - cur_resistance) / price_range * 5, 1.0)
                    signals.append(
                        Signal(
                            timestamp=now,
                            symbol=symbol,
                            signal_type=SignalType.LONG,
                            strength=max(strength, 0.1),
                            stop_loss=cur_resistance,
                            metadata={
                                "support": cur_support,
                                "resistance": cur_resistance,
                                "mode": "breakout",
                            },
                        )
                    )

                # Breakdown below support
                elif cur_close < cur_support and prev_close >= prev_support:
                    strength = min((cur_support - cur_close) / price_range * 5, 1.0)
                    signals.append(
                        Signal(
                            timestamp=now,
                            symbol=symbol,
                            signal_type=SignalType.SHORT,
                            strength=max(strength, 0.1),
                            stop_loss=cur_support,
                            metadata={
                                "support": cur_support,
                                "resistance": cur_resistance,
                                "mode": "breakout",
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


# ---------------------------------------------------------------------------
# Section 3.15 -- Channel Breakout (Donchian)
# ---------------------------------------------------------------------------


class ChannelBreakoutStrategyConfig(Config):
    symbols: list[str]
    entry_period: int = 20
    exit_period: int = 10


class ChannelBreakoutStrategy(Strategy[ChannelBreakoutStrategyConfig]):
    """Donchian channel breakout strategy (Section 3.15).

    The Donchian channel is defined by the highest high and lowest low over
    the past N bars.  A breakout above the upper channel triggers a long; a
    breakdown below the lower channel triggers a short.  Exit on the
    opposite channel touch or a middle-channel cross.

    Parameters
    ----------
    symbols : list[str]
    entry_period : int
        Lookback for entry channel (default 20).
    exit_period : int
        Lookback for exit channel (default 10).  Typically shorter than entry.
    """

    name: str = "Channel Breakout (3.15)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.entry_period + 2:
                continue

            high = df["High"]
            low = df["Low"]
            close = df["Close"]

            # Entry channel (uses data *before* the current bar to avoid look-ahead)
            upper_entry = high.shift(1).rolling(self.config.entry_period).max()
            lower_entry = low.shift(1).rolling(self.config.entry_period).min()

            # Exit channel (shorter period)
            upper_exit = high.shift(1).rolling(self.config.exit_period).max()
            lower_exit = low.shift(1).rolling(self.config.exit_period).min()

            cur_close = float(close.iloc[-1])
            prev_close = float(close.iloc[-2])

            cur_upper = float(upper_entry.iloc[-1])
            cur_lower = float(lower_entry.iloc[-1])
            cur_upper_exit = float(upper_exit.iloc[-1])
            cur_lower_exit = float(lower_exit.iloc[-1])

            if any(
                np.isnan(v)
                for v in [cur_upper, cur_lower, cur_upper_exit, cur_lower_exit]
            ):
                continue

            channel_width = cur_upper - cur_lower
            if channel_width <= 0:
                continue

            # Breakout above upper channel => long
            if cur_close > cur_upper and prev_close <= float(upper_entry.iloc[-2]):
                strength = min((cur_close - cur_upper) / channel_width * 5, 1.0)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=max(strength, 0.1),
                        stop_loss=cur_lower_exit,
                        metadata={
                            "upper_channel": cur_upper,
                            "lower_channel": cur_lower,
                            "channel_width": channel_width,
                        },
                    )
                )

            # Breakdown below lower channel => short
            elif cur_close < cur_lower and prev_close >= float(lower_entry.iloc[-2]):
                strength = min((cur_lower - cur_close) / channel_width * 5, 1.0)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=max(strength, 0.1),
                        stop_loss=cur_upper_exit,
                        metadata={
                            "upper_channel": cur_upper,
                            "lower_channel": cur_lower,
                            "channel_width": channel_width,
                        },
                    )
                )

            # Exit signals on the shorter exit channel
            elif cur_close < cur_lower_exit and prev_close >= float(
                lower_exit.iloc[-2]
            ):
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.EXIT_LONG,
                        strength=0.5,
                        metadata={"exit_channel": cur_lower_exit},
                    )
                )
            elif cur_close > cur_upper_exit and prev_close <= float(
                upper_exit.iloc[-2]
            ):
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.EXIT_SHORT,
                        strength=0.5,
                        metadata={"exit_channel": cur_upper_exit},
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=max(self.config.entry_period, self.config.exit_period) + 30,
        )

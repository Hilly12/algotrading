"""Synthetic forward and combo strategies (2.10 - 2.13).

Long Synthetic Forward (2.10):
    Buy ATM call + sell ATM put at the same strike and expiry.
    Replicates a long stock position using options.

Short Synthetic Forward (2.11):
    Sell ATM call + buy ATM put at the same strike and expiry.
    Replicates a short stock position using options.

Long Combo (2.12):
    Buy OTM call + sell OTM put (different strikes, same expiry).
    Bullish position similar to a synthetic forward but with a gap
    between strikes that creates a neutral zone.

Short Combo (2.13):
    Sell OTM call + buy OTM put (different strikes, same expiry).
    Bearish position, mirror image of the long combo.
"""

from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, OptionChain, Timeframe

from .helpers import (
    build_signal,
    get_atm_strike,
    get_otm_call,
    get_otm_put,
    get_underlying_price,
    is_bearish_trend,
    is_bullish_trend,
    make_leg,
    make_option_symbol,
    mid_price,
)


class LongSyntheticForwardConfig(Config):
    underlying: str


class LongSyntheticForward(Strategy[LongSyntheticForwardConfig]):
    """Long Synthetic Forward (Section 2.10).

    Legs:
        1. Long ATM call   (ratio=1)
        2. Short ATM put   (ratio=1)

    Same strike, same expiry. Replicates long stock.
    Entry: Bullish outlook.
    """

    name = "Long Synthetic Forward"
    asset_classes = [AssetClass.OPTION]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.config.underlying)
        if spot is None:
            return []

        if not is_bullish_trend(data, self.config.underlying):
            return []

        atm_call = get_atm_strike(option_chain, spot, "call")
        atm_put = get_atm_strike(option_chain, spot, "put")

        if atm_call is None or atm_put is None:
            return []

        # Use the same strike for both legs
        strike = atm_call.strike
        # Find matching put at same strike
        from .helpers import find_nearest_to_target

        matched_put = find_nearest_to_target(option_chain, strike, "put")
        if matched_put is None:
            matched_put = atm_put

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.LONG,
                price_target=mid_price(atm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, matched_put),
                SignalType.SHORT,
                price_target=mid_price(matched_put),
            ),
        ]

        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.8,
                metadata={
                    "strategy": "long_synthetic_forward",
                    "strike": strike,
                    "call_premium": mid_price(atm_call),
                    "put_premium": mid_price(matched_put),
                    "spot": spot,
                },
            )
        ]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            need_options_chain=True,
        )


class ShortSyntheticForwardConfig(Config):
    underlying: str


class ShortSyntheticForward(Strategy[ShortSyntheticForwardConfig]):
    """Short Synthetic Forward (Section 2.11).

    Legs:
        1. Short ATM call  (ratio=1)
        2. Long ATM put    (ratio=1)

    Same strike, same expiry. Replicates short stock.
    Entry: Bearish outlook.
    """

    name = "Short Synthetic Forward"
    asset_classes = [AssetClass.OPTION]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.config.underlying)
        if spot is None:
            return []

        if not is_bearish_trend(data, self.config.underlying):
            return []

        atm_call = get_atm_strike(option_chain, spot, "call")
        atm_put = get_atm_strike(option_chain, spot, "put")

        if atm_call is None or atm_put is None:
            return []

        strike = atm_call.strike
        from .helpers import find_nearest_to_target

        matched_put = find_nearest_to_target(option_chain, strike, "put")
        if matched_put is None:
            matched_put = atm_put

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.SHORT,
                price_target=mid_price(atm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, matched_put),
                SignalType.LONG,
                price_target=mid_price(matched_put),
            ),
        ]

        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.SHORT,
                legs=legs,
                strength=0.8,
                metadata={
                    "strategy": "short_synthetic_forward",
                    "strike": strike,
                    "call_premium": mid_price(atm_call),
                    "put_premium": mid_price(matched_put),
                    "spot": spot,
                },
            )
        ]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            need_options_chain=True,
        )


class LongComboConfig(Config):
    underlying: str
    call_offset: float = 0.03
    put_offset: float = 0.03


class LongCombo(Strategy[LongComboConfig]):
    """Long Combo (Section 2.12).

    Legs:
        1. Long OTM call   (ratio=1)
        2. Short OTM put   (ratio=1)

    Different strikes (call strike > put strike), same expiry.
    Creates a bullish position with a neutral zone between strikes.
    Entry: Bullish outlook.
    """

    name = "Long Combo"
    asset_classes = [AssetClass.OPTION]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.config.underlying)
        if spot is None:
            return []

        if not is_bullish_trend(data, self.config.underlying):
            return []

        otm_call = get_otm_call(option_chain, spot, offset=self.config.call_offset)
        otm_put = get_otm_put(option_chain, spot, offset=self.config.put_offset)

        if otm_call is None or otm_put is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, otm_call),
                SignalType.LONG,
                price_target=mid_price(otm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, otm_put),
                SignalType.SHORT,
                price_target=mid_price(otm_put),
            ),
        ]

        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.7,
                metadata={
                    "strategy": "long_combo",
                    "call_strike": otm_call.strike,
                    "put_strike": otm_put.strike,
                    "spot": spot,
                },
            )
        ]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            need_options_chain=True,
        )


class ShortComboConfig(Config):
    underlying: str
    call_offset: float = 0.03
    put_offset: float = 0.03


class ShortCombo(Strategy[ShortComboConfig]):
    """Short Combo (Section 2.13).

    Legs:
        1. Short OTM call  (ratio=1)
        2. Long OTM put    (ratio=1)

    Different strikes (call strike > put strike), same expiry.
    Creates a bearish position with a neutral zone between strikes.
    Entry: Bearish outlook.
    """

    name = "Short Combo"
    asset_classes = [AssetClass.OPTION]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.config.underlying)
        if spot is None:
            return []

        if not is_bearish_trend(data, self.config.underlying):
            return []

        otm_call = get_otm_call(option_chain, spot, offset=self.config.call_offset)
        otm_put = get_otm_put(option_chain, spot, offset=self.config.put_offset)

        if otm_call is None or otm_put is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, otm_call),
                SignalType.SHORT,
                price_target=mid_price(otm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, otm_put),
                SignalType.LONG,
                price_target=mid_price(otm_put),
            ),
        ]

        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.SHORT,
                legs=legs,
                strength=0.7,
                metadata={
                    "strategy": "short_combo",
                    "call_strike": otm_call.strike,
                    "put_strike": otm_put.strike,
                    "spot": spot,
                },
            )
        ]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            need_options_chain=True,
        )

"""Vertical spread strategies (2.6 - 2.9).

Bull Call Spread (2.6):
    Buy a lower-strike call, sell a higher-strike call (same expiry).
    Debit spread with limited risk and limited profit. Bullish outlook.

Bull Put Spread (2.7):
    Sell a higher-strike put, buy a lower-strike put (same expiry).
    Credit spread with limited risk and limited profit. Bullish outlook.

Bear Call Spread (2.8):
    Sell a lower-strike call, buy a higher-strike call (same expiry).
    Credit spread. Bearish outlook.

Bear Put Spread (2.9):
    Buy a higher-strike put, sell a lower-strike put (same expiry).
    Debit spread. Bearish outlook.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, OptionChain, Timeframe

from .helpers import (
    build_signal,
    find_nearest_to_target,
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


class BullCallSpread(Strategy):
    """Bull Call Spread (Section 2.6).

    Legs:
        1. Long call at lower strike K1  (ratio=1)
        2. Short call at higher strike K2 (ratio=1)

    Entry: Bullish trend; moderate bullish conviction.
    Max profit = K2 - K1 - net debit.  Max loss = net debit.
    """

    name = "Bull Call Spread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        lower_offset: float = 0.0,
        upper_offset: float = 0.05,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            lower_offset=lower_offset,
            upper_offset=upper_offset,
            **params,
        )
        self.underlying = underlying
        self.lower_offset = lower_offset
        self.upper_offset = upper_offset

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bullish_trend(data, self.underlying):
            return []

        lower_target = spot * (1 + self.lower_offset)
        upper_target = spot * (1 + self.upper_offset)

        long_call = find_nearest_to_target(option_chain, lower_target, "call")
        short_call = find_nearest_to_target(option_chain, upper_target, "call")

        if long_call is None or short_call is None:
            return []
        if long_call.strike >= short_call.strike:
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, long_call), SignalType.LONG, price_target=mid_price(long_call)),
            make_leg(make_option_symbol(self.underlying, short_call), SignalType.SHORT, price_target=mid_price(short_call)),
        ]

        net_debit = mid_price(long_call) - mid_price(short_call)

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.LONG,
            legs=legs,
            strength=0.7,
            metadata={
                "strategy": "bull_call_spread",
                "K1": long_call.strike,
                "K2": short_call.strike,
                "net_debit": net_debit,
                "max_profit": short_call.strike - long_call.strike - net_debit,
                "spot": spot,
            },
        )]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            need_options_chain=True,
        )


class BullPutSpread(Strategy):
    """Bull Put Spread (Section 2.7).

    Legs:
        1. Short put at higher strike K2 (ratio=1)
        2. Long put at lower strike K1   (ratio=1)

    Entry: Bullish trend; credit spread.
    Max profit = net credit.  Max loss = K2 - K1 - net credit.
    """

    name = "Bull Put Spread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        lower_offset: float = 0.05,
        upper_offset: float = 0.0,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            lower_offset=lower_offset,
            upper_offset=upper_offset,
            **params,
        )
        self.underlying = underlying
        self.lower_offset = lower_offset
        self.upper_offset = upper_offset

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bullish_trend(data, self.underlying):
            return []

        lower_target = spot * (1 - self.lower_offset)
        upper_target = spot * (1 - self.upper_offset)

        long_put = find_nearest_to_target(option_chain, lower_target, "put")
        short_put = find_nearest_to_target(option_chain, upper_target, "put")

        if long_put is None or short_put is None:
            return []
        if long_put.strike >= short_put.strike:
            return []

        net_credit = mid_price(short_put) - mid_price(long_put)

        legs = [
            make_leg(make_option_symbol(self.underlying, short_put), SignalType.SHORT, price_target=mid_price(short_put)),
            make_leg(make_option_symbol(self.underlying, long_put), SignalType.LONG, price_target=mid_price(long_put)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.LONG,
            legs=legs,
            strength=0.7,
            metadata={
                "strategy": "bull_put_spread",
                "K1": long_put.strike,
                "K2": short_put.strike,
                "net_credit": net_credit,
                "max_loss": short_put.strike - long_put.strike - net_credit,
                "spot": spot,
            },
        )]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            need_options_chain=True,
        )


class BearCallSpread(Strategy):
    """Bear Call Spread (Section 2.8).

    Legs:
        1. Short call at lower strike K1  (ratio=1)
        2. Long call at higher strike K2  (ratio=1)

    Entry: Bearish trend; credit spread.
    Max profit = net credit.  Max loss = K2 - K1 - net credit.
    """

    name = "Bear Call Spread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        lower_offset: float = 0.0,
        upper_offset: float = 0.05,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            lower_offset=lower_offset,
            upper_offset=upper_offset,
            **params,
        )
        self.underlying = underlying
        self.lower_offset = lower_offset
        self.upper_offset = upper_offset

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bearish_trend(data, self.underlying):
            return []

        lower_target = spot * (1 + self.lower_offset)
        upper_target = spot * (1 + self.upper_offset)

        short_call = find_nearest_to_target(option_chain, lower_target, "call")
        long_call = find_nearest_to_target(option_chain, upper_target, "call")

        if short_call is None or long_call is None:
            return []
        if short_call.strike >= long_call.strike:
            return []

        net_credit = mid_price(short_call) - mid_price(long_call)

        legs = [
            make_leg(make_option_symbol(self.underlying, short_call), SignalType.SHORT, price_target=mid_price(short_call)),
            make_leg(make_option_symbol(self.underlying, long_call), SignalType.LONG, price_target=mid_price(long_call)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.SHORT,
            legs=legs,
            strength=0.7,
            metadata={
                "strategy": "bear_call_spread",
                "K1": short_call.strike,
                "K2": long_call.strike,
                "net_credit": net_credit,
                "max_loss": long_call.strike - short_call.strike - net_credit,
                "spot": spot,
            },
        )]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            need_options_chain=True,
        )


class BearPutSpread(Strategy):
    """Bear Put Spread (Section 2.9).

    Legs:
        1. Long put at higher strike K2   (ratio=1)
        2. Short put at lower strike K1   (ratio=1)

    Entry: Bearish trend; debit spread.
    Max profit = K2 - K1 - net debit.  Max loss = net debit.
    """

    name = "Bear Put Spread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        lower_offset: float = 0.05,
        upper_offset: float = 0.0,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            lower_offset=lower_offset,
            upper_offset=upper_offset,
            **params,
        )
        self.underlying = underlying
        self.lower_offset = lower_offset
        self.upper_offset = upper_offset

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bearish_trend(data, self.underlying):
            return []

        lower_target = spot * (1 - self.lower_offset)
        upper_target = spot * (1 - self.upper_offset)

        short_put = find_nearest_to_target(option_chain, lower_target, "put")
        long_put = find_nearest_to_target(option_chain, upper_target, "put")

        if short_put is None or long_put is None:
            return []
        if short_put.strike >= long_put.strike:
            return []

        net_debit = mid_price(long_put) - mid_price(short_put)

        legs = [
            make_leg(make_option_symbol(self.underlying, long_put), SignalType.LONG, price_target=mid_price(long_put)),
            make_leg(make_option_symbol(self.underlying, short_put), SignalType.SHORT, price_target=mid_price(short_put)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.SHORT,
            legs=legs,
            strength=0.7,
            metadata={
                "strategy": "bear_put_spread",
                "K1": short_put.strike,
                "K2": long_put.strike,
                "net_debit": net_debit,
                "max_profit": long_put.strike - short_put.strike - net_debit,
                "spot": spot,
            },
        )]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            need_options_chain=True,
        )

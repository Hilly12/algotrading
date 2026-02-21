"""Ladder (Christmas tree) strategies (2.14 - 2.17).

Bull Call Ladder (2.14):
    Buy 1 ITM/ATM call, sell 1 OTM call, sell 1 further OTM call.
    Modified bull call spread with an extra short call.
    Profits if the stock rises moderately; has unlimited risk above K3.

Bull Put Ladder (2.15):
    Sell 1 ATM/ITM put, buy 1 OTM put, buy 1 further OTM put.
    Modified bull put spread with an extra long put.
    Profits if stock rises; also profits if stock drops sharply past K1.

Bear Call Ladder (2.16):
    Sell 1 ATM/ITM call, buy 1 OTM call, buy 1 further OTM call.
    Modified bear call spread with an extra long call.
    Profits if stock drops; also profits if stock rallies sharply past K3.

Bear Put Ladder (2.17):
    Buy 1 ITM/ATM put, sell 1 OTM put, sell 1 further OTM put.
    Modified bear put spread with an extra short put.
    Profits if stock drops moderately; has unlimited risk below K1.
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
    get_underlying_price,
    is_bearish_trend,
    is_bullish_trend,
    make_leg,
    make_option_symbol,
    mid_price,
)


class BullCallLadder(Strategy):
    """Bull Call Ladder (Section 2.14).

    Legs:
        1. Long call at K1 (ATM or slightly ITM)   ratio=1
        2. Short call at K2 (OTM)                   ratio=1
        3. Short call at K3 (further OTM)           ratio=1

    K1 < K2 < K3.  Entry: moderately bullish.
    """

    name = "Bull Call Ladder"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        k2_offset: float = 0.03,
        k3_offset: float = 0.06,
        **params: Any,
    ) -> None:
        super().__init__(underlying=underlying, k2_offset=k2_offset, k3_offset=k3_offset, **params)
        self.underlying = underlying
        self.k2_offset = k2_offset
        self.k3_offset = k3_offset

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bullish_trend(data, self.underlying):
            return []

        k1_opt = get_atm_strike(option_chain, spot, "call")
        k2_opt = find_nearest_to_target(option_chain, spot * (1 + self.k2_offset), "call")
        k3_opt = find_nearest_to_target(option_chain, spot * (1 + self.k3_offset), "call")

        if k1_opt is None or k2_opt is None or k3_opt is None:
            return []
        if not (k1_opt.strike < k2_opt.strike < k3_opt.strike):
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, k1_opt), SignalType.LONG, price_target=mid_price(k1_opt)),
            make_leg(make_option_symbol(self.underlying, k2_opt), SignalType.SHORT, price_target=mid_price(k2_opt)),
            make_leg(make_option_symbol(self.underlying, k3_opt), SignalType.SHORT, price_target=mid_price(k3_opt)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.LONG,
            legs=legs,
            strength=0.6,
            metadata={
                "strategy": "bull_call_ladder",
                "K1": k1_opt.strike,
                "K2": k2_opt.strike,
                "K3": k3_opt.strike,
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


class BullPutLadder(Strategy):
    """Bull Put Ladder (Section 2.15).

    Legs:
        1. Short put at K3 (ATM or slightly ITM)   ratio=1
        2. Long put at K2 (OTM)                    ratio=1
        3. Long put at K1 (further OTM)            ratio=1

    K1 < K2 < K3.  Entry: moderately bullish with downside protection.
    """

    name = "Bull Put Ladder"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        k2_offset: float = 0.03,
        k1_offset: float = 0.06,
        **params: Any,
    ) -> None:
        super().__init__(underlying=underlying, k2_offset=k2_offset, k1_offset=k1_offset, **params)
        self.underlying = underlying
        self.k2_offset = k2_offset
        self.k1_offset = k1_offset

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bullish_trend(data, self.underlying):
            return []

        k3_opt = get_atm_strike(option_chain, spot, "put")
        k2_opt = find_nearest_to_target(option_chain, spot * (1 - self.k2_offset), "put")
        k1_opt = find_nearest_to_target(option_chain, spot * (1 - self.k1_offset), "put")

        if k1_opt is None or k2_opt is None or k3_opt is None:
            return []
        if not (k1_opt.strike < k2_opt.strike < k3_opt.strike):
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, k3_opt), SignalType.SHORT, price_target=mid_price(k3_opt)),
            make_leg(make_option_symbol(self.underlying, k2_opt), SignalType.LONG, price_target=mid_price(k2_opt)),
            make_leg(make_option_symbol(self.underlying, k1_opt), SignalType.LONG, price_target=mid_price(k1_opt)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.LONG,
            legs=legs,
            strength=0.6,
            metadata={
                "strategy": "bull_put_ladder",
                "K1": k1_opt.strike,
                "K2": k2_opt.strike,
                "K3": k3_opt.strike,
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


class BearCallLadder(Strategy):
    """Bear Call Ladder (Section 2.16).

    Legs:
        1. Short call at K1 (ATM or slightly ITM)  ratio=1
        2. Long call at K2 (OTM)                   ratio=1
        3. Long call at K3 (further OTM)           ratio=1

    K1 < K2 < K3.  Entry: moderately bearish with upside protection.
    """

    name = "Bear Call Ladder"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        k2_offset: float = 0.03,
        k3_offset: float = 0.06,
        **params: Any,
    ) -> None:
        super().__init__(underlying=underlying, k2_offset=k2_offset, k3_offset=k3_offset, **params)
        self.underlying = underlying
        self.k2_offset = k2_offset
        self.k3_offset = k3_offset

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bearish_trend(data, self.underlying):
            return []

        k1_opt = get_atm_strike(option_chain, spot, "call")
        k2_opt = find_nearest_to_target(option_chain, spot * (1 + self.k2_offset), "call")
        k3_opt = find_nearest_to_target(option_chain, spot * (1 + self.k3_offset), "call")

        if k1_opt is None or k2_opt is None or k3_opt is None:
            return []
        if not (k1_opt.strike < k2_opt.strike < k3_opt.strike):
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, k1_opt), SignalType.SHORT, price_target=mid_price(k1_opt)),
            make_leg(make_option_symbol(self.underlying, k2_opt), SignalType.LONG, price_target=mid_price(k2_opt)),
            make_leg(make_option_symbol(self.underlying, k3_opt), SignalType.LONG, price_target=mid_price(k3_opt)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.SHORT,
            legs=legs,
            strength=0.6,
            metadata={
                "strategy": "bear_call_ladder",
                "K1": k1_opt.strike,
                "K2": k2_opt.strike,
                "K3": k3_opt.strike,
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


class BearPutLadder(Strategy):
    """Bear Put Ladder (Section 2.17).

    Legs:
        1. Long put at K3 (ATM or slightly ITM)    ratio=1
        2. Short put at K2 (OTM)                   ratio=1
        3. Short put at K1 (further OTM)           ratio=1

    K1 < K2 < K3.  Entry: moderately bearish.
    """

    name = "Bear Put Ladder"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        k2_offset: float = 0.03,
        k1_offset: float = 0.06,
        **params: Any,
    ) -> None:
        super().__init__(underlying=underlying, k2_offset=k2_offset, k1_offset=k1_offset, **params)
        self.underlying = underlying
        self.k2_offset = k2_offset
        self.k1_offset = k1_offset

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bearish_trend(data, self.underlying):
            return []

        k3_opt = get_atm_strike(option_chain, spot, "put")
        k2_opt = find_nearest_to_target(option_chain, spot * (1 - self.k2_offset), "put")
        k1_opt = find_nearest_to_target(option_chain, spot * (1 - self.k1_offset), "put")

        if k1_opt is None or k2_opt is None or k3_opt is None:
            return []
        if not (k1_opt.strike < k2_opt.strike < k3_opt.strike):
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, k3_opt), SignalType.LONG, price_target=mid_price(k3_opt)),
            make_leg(make_option_symbol(self.underlying, k2_opt), SignalType.SHORT, price_target=mid_price(k2_opt)),
            make_leg(make_option_symbol(self.underlying, k1_opt), SignalType.SHORT, price_target=mid_price(k1_opt)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.SHORT,
            legs=legs,
            strength=0.6,
            metadata={
                "strategy": "bear_put_ladder",
                "K1": k1_opt.strike,
                "K2": k2_opt.strike,
                "K3": k3_opt.strike,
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

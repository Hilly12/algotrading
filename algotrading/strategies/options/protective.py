"""Protective put (2.4) and Protective call (2.5) strategies.

Protective Put (2.4):
    Buy (or hold) the underlying and buy an OTM put as insurance.
    Limits downside risk while preserving unlimited upside.
    Equivalent to a synthetic long call position.

Protective Call (2.5):
    Short the underlying and buy an OTM call as insurance.
    Limits upside risk on the short while preserving downside profit potential.
    Equivalent to a synthetic long put position.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, OptionChain, Timeframe

from .helpers import (
    build_signal,
    get_otm_call,
    get_otm_put,
    get_underlying_price,
    is_bullish_trend,
    is_bearish_trend,
    is_low_iv_environment,
    make_leg,
    make_option_symbol,
    mid_price,
)


class ProtectivePut(Strategy):
    """Protective Put (Section 2.4).

    Legs:
        1. Long underlying stock  (ratio=1)
        2. Long OTM put           (ratio=1)

    Entry conditions:
        - Bullish trend on the underlying
        - Low IV preferred (cheaper insurance)

    Parameters:
        underlying: ticker of the underlying stock
        put_offset: how far OTM the put strike should be (e.g. 0.05 = 5%)
        iv_threshold: maximum IV rank to enter (0-1); set to 1 to disable
    """

    name = "Protective Put"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        put_offset: float = 0.05,
        iv_threshold: float = 1.0,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            put_offset=put_offset,
            iv_threshold=iv_threshold,
            **params,
        )
        self.underlying = underlying
        self.put_offset = put_offset
        self.iv_threshold = iv_threshold

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        # Long stock implies bullish stance
        if not is_bullish_trend(data, self.underlying):
            return []

        # Prefer low IV for cheaper puts
        if self.iv_threshold < 1.0 and not is_low_iv_environment(
            option_chain, data, self.underlying, threshold=self.iv_threshold
        ):
            return []

        put = get_otm_put(option_chain, spot, offset=self.put_offset)
        if put is None:
            return []

        put_sym = make_option_symbol(self.underlying, put)

        legs = [
            make_leg(self.underlying, SignalType.LONG, ratio=1.0),
            make_leg(put_sym, SignalType.LONG, ratio=1.0, price_target=mid_price(put)),
        ]

        signal = build_signal(
            underlying=self.underlying,
            signal_type=SignalType.LONG,
            legs=legs,
            strength=0.7,
            metadata={
                "strategy": "protective_put",
                "strike": put.strike,
                "premium": mid_price(put),
                "spot": spot,
            },
        )
        return [signal]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            need_options_chain=True,
        )


class ProtectiveCall(Strategy):
    """Protective Call (Section 2.5).

    Legs:
        1. Short underlying stock  (ratio=1)
        2. Long OTM call           (ratio=1)

    Entry conditions:
        - Bearish trend on the underlying
        - Low IV preferred (cheaper calls)

    Parameters:
        underlying: ticker of the underlying stock
        call_offset: how far OTM the call strike should be (e.g. 0.05 = 5%)
        iv_threshold: maximum IV rank to enter (0-1); set to 1 to disable
    """

    name = "Protective Call"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        call_offset: float = 0.05,
        iv_threshold: float = 1.0,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            call_offset=call_offset,
            iv_threshold=iv_threshold,
            **params,
        )
        self.underlying = underlying
        self.call_offset = call_offset
        self.iv_threshold = iv_threshold

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bearish_trend(data, self.underlying):
            return []

        if self.iv_threshold < 1.0 and not is_low_iv_environment(
            option_chain, data, self.underlying, threshold=self.iv_threshold
        ):
            return []

        call = get_otm_call(option_chain, spot, offset=self.call_offset)
        if call is None:
            return []

        call_sym = make_option_symbol(self.underlying, call)

        legs = [
            make_leg(self.underlying, SignalType.SHORT, ratio=1.0),
            make_leg(call_sym, SignalType.LONG, ratio=1.0, price_target=mid_price(call)),
        ]

        signal = build_signal(
            underlying=self.underlying,
            signal_type=SignalType.SHORT,
            legs=legs,
            strength=0.7,
            metadata={
                "strategy": "protective_call",
                "strike": call.strike,
                "premium": mid_price(call),
                "spot": spot,
            },
        )
        return [signal]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            need_options_chain=True,
        )

"""Calendar and diagonal spread strategies (2.18 - 2.21).

Calendar Call Spread (2.18):
    Sell near-term call, buy far-term call at the same strike.
    Profits from time decay differential; the near-term option decays
    faster.  Best when underlying stays near the strike.

Calendar Put Spread (2.19):
    Sell near-term put, buy far-term put at the same strike.
    Same theta-decay logic as the call calendar.

Diagonal Call Spread (2.20):
    Sell near-term OTM call, buy far-term ITM/ATM call at a different
    (lower) strike.  Combines calendar spread with a vertical spread.

Diagonal Put Spread (2.21):
    Sell near-term OTM put, buy far-term ITM/ATM put at a different
    (higher) strike.  Mirror of the diagonal call spread.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, OptionChain, OptionQuote, Timeframe

from .helpers import (
    build_signal,
    filter_chain_by_expiry,
    find_nearest_to_target,
    get_atm_strike,
    get_far_term_expiry,
    get_near_term_expiry,
    get_underlying_price,
    is_neutral_outlook,
    make_leg,
    make_option_symbol,
    mid_price,
)


# ---------------------------------------------------------------------------
# Internal helper: build a sub-chain restricted to one expiry
# ---------------------------------------------------------------------------

def _sub_chain(chain: OptionChain, expiry: datetime) -> OptionChain:
    """Create an OptionChain containing only quotes at a given expiry."""
    return OptionChain(
        underlying=chain.underlying,
        timestamp=chain.timestamp,
        quotes=filter_chain_by_expiry(chain, expiry),
    )


class CalendarCallSpread(Strategy):
    """Calendar Call Spread (Section 2.18).

    Legs:
        1. Short near-term call at strike K  (ratio=1)
        2. Long far-term call at strike K    (ratio=1)

    Same strike, different expiries.
    Entry: neutral / mildly bullish; benefits from near-term theta decay.
    """

    name = "Calendar Call Spread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        near_dte: int = 30,
        far_dte: int = 60,
        **params: Any,
    ) -> None:
        super().__init__(underlying=underlying, near_dte=near_dte, far_dte=far_dte, **params)
        self.underlying = underlying
        self.near_dte = near_dte
        self.far_dte = far_dte

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        # Calendar spreads favour range-bound environments
        if not is_neutral_outlook(data, self.underlying, threshold=0.06):
            return []

        near_expiry = get_near_term_expiry(option_chain, min_dte=self.near_dte)
        far_expiry = get_far_term_expiry(option_chain, min_dte=self.far_dte)
        if near_expiry is None or far_expiry is None or near_expiry >= far_expiry:
            return []

        near_chain = _sub_chain(option_chain, near_expiry)
        far_chain = _sub_chain(option_chain, far_expiry)

        near_call = get_atm_strike(near_chain, spot, "call")
        if near_call is None:
            return []

        # Match far-term at the same strike
        far_call = find_nearest_to_target(far_chain, near_call.strike, "call")
        if far_call is None:
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, near_call), SignalType.SHORT, price_target=mid_price(near_call)),
            make_leg(make_option_symbol(self.underlying, far_call), SignalType.LONG, price_target=mid_price(far_call)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.LONG,
            legs=legs,
            strength=0.6,
            metadata={
                "strategy": "calendar_call_spread",
                "strike": near_call.strike,
                "near_expiry": str(near_expiry),
                "far_expiry": str(far_expiry),
                "net_debit": mid_price(far_call) - mid_price(near_call),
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


class CalendarPutSpread(Strategy):
    """Calendar Put Spread (Section 2.19).

    Legs:
        1. Short near-term put at strike K  (ratio=1)
        2. Long far-term put at strike K    (ratio=1)

    Same strike, different expiries.
    Entry: neutral / mildly bearish; benefits from near-term theta decay.
    """

    name = "Calendar Put Spread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        near_dte: int = 30,
        far_dte: int = 60,
        **params: Any,
    ) -> None:
        super().__init__(underlying=underlying, near_dte=near_dte, far_dte=far_dte, **params)
        self.underlying = underlying
        self.near_dte = near_dte
        self.far_dte = far_dte

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_neutral_outlook(data, self.underlying, threshold=0.06):
            return []

        near_expiry = get_near_term_expiry(option_chain, min_dte=self.near_dte)
        far_expiry = get_far_term_expiry(option_chain, min_dte=self.far_dte)
        if near_expiry is None or far_expiry is None or near_expiry >= far_expiry:
            return []

        near_chain = _sub_chain(option_chain, near_expiry)
        far_chain = _sub_chain(option_chain, far_expiry)

        near_put = get_atm_strike(near_chain, spot, "put")
        if near_put is None:
            return []

        far_put = find_nearest_to_target(far_chain, near_put.strike, "put")
        if far_put is None:
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, near_put), SignalType.SHORT, price_target=mid_price(near_put)),
            make_leg(make_option_symbol(self.underlying, far_put), SignalType.LONG, price_target=mid_price(far_put)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.LONG,
            legs=legs,
            strength=0.6,
            metadata={
                "strategy": "calendar_put_spread",
                "strike": near_put.strike,
                "near_expiry": str(near_expiry),
                "far_expiry": str(far_expiry),
                "net_debit": mid_price(far_put) - mid_price(near_put),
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


class DiagonalCallSpread(Strategy):
    """Diagonal Call Spread (Section 2.20).

    Legs:
        1. Short near-term OTM call at K2  (ratio=1)
        2. Long far-term ATM/ITM call at K1 (ratio=1)

    K1 < K2, different expiries.
    Combines a calendar spread with a bull call spread.
    Entry: mildly bullish.
    """

    name = "Diagonal Call Spread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        near_dte: int = 30,
        far_dte: int = 60,
        otm_offset: float = 0.03,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            near_dte=near_dte,
            far_dte=far_dte,
            otm_offset=otm_offset,
            **params,
        )
        self.underlying = underlying
        self.near_dte = near_dte
        self.far_dte = far_dte
        self.otm_offset = otm_offset

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        near_expiry = get_near_term_expiry(option_chain, min_dte=self.near_dte)
        far_expiry = get_far_term_expiry(option_chain, min_dte=self.far_dte)
        if near_expiry is None or far_expiry is None or near_expiry >= far_expiry:
            return []

        near_chain = _sub_chain(option_chain, near_expiry)
        far_chain = _sub_chain(option_chain, far_expiry)

        # Near-term: sell OTM call
        near_call = find_nearest_to_target(near_chain, spot * (1 + self.otm_offset), "call")
        # Far-term: buy ATM call
        far_call = get_atm_strike(far_chain, spot, "call")

        if near_call is None or far_call is None:
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, near_call), SignalType.SHORT, price_target=mid_price(near_call)),
            make_leg(make_option_symbol(self.underlying, far_call), SignalType.LONG, price_target=mid_price(far_call)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.LONG,
            legs=legs,
            strength=0.6,
            metadata={
                "strategy": "diagonal_call_spread",
                "near_strike": near_call.strike,
                "far_strike": far_call.strike,
                "near_expiry": str(near_expiry),
                "far_expiry": str(far_expiry),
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


class DiagonalPutSpread(Strategy):
    """Diagonal Put Spread (Section 2.21).

    Legs:
        1. Short near-term OTM put at K1  (ratio=1)
        2. Long far-term ATM/ITM put at K2 (ratio=1)

    K1 < K2, different expiries.
    Combines a calendar spread with a bear put spread.
    Entry: mildly bearish.
    """

    name = "Diagonal Put Spread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        near_dte: int = 30,
        far_dte: int = 60,
        otm_offset: float = 0.03,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            near_dte=near_dte,
            far_dte=far_dte,
            otm_offset=otm_offset,
            **params,
        )
        self.underlying = underlying
        self.near_dte = near_dte
        self.far_dte = far_dte
        self.otm_offset = otm_offset

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        option_chain: OptionChain | None = kwargs.get("option_chain")
        if option_chain is None:
            return []

        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        near_expiry = get_near_term_expiry(option_chain, min_dte=self.near_dte)
        far_expiry = get_far_term_expiry(option_chain, min_dte=self.far_dte)
        if near_expiry is None or far_expiry is None or near_expiry >= far_expiry:
            return []

        near_chain = _sub_chain(option_chain, near_expiry)
        far_chain = _sub_chain(option_chain, far_expiry)

        # Near-term: sell OTM put
        near_put = find_nearest_to_target(near_chain, spot * (1 - self.otm_offset), "put")
        # Far-term: buy ATM put
        far_put = get_atm_strike(far_chain, spot, "put")

        if near_put is None or far_put is None:
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, near_put), SignalType.SHORT, price_target=mid_price(near_put)),
            make_leg(make_option_symbol(self.underlying, far_put), SignalType.LONG, price_target=mid_price(far_put)),
        ]

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.SHORT,
            legs=legs,
            strength=0.6,
            metadata={
                "strategy": "diagonal_put_spread",
                "near_strike": near_put.strike,
                "far_strike": far_put.strike,
                "near_expiry": str(near_expiry),
                "far_expiry": str(far_expiry),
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

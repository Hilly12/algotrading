"""Condor spread strategies (2.46 - 2.51).

Long Call Condor (2.46):
    Buy 1 K1 call, sell 1 K2 call, sell 1 K3 call, buy 1 K4 call.
    K1 < K2 < K3 < K4.  Wider profit zone than butterfly.
    Neutral, range-bound strategy.

Long Put Condor (2.47):
    Buy 1 K1 put, sell 1 K2 put, sell 1 K3 put, buy 1 K4 put.
    Same payoff as long call condor (put-call parity).

Short Call Condor (2.48):
    Sell 1 K1 call, buy 1 K2 call, buy 1 K3 call, sell 1 K4 call.
    Opposite of long call condor; profits from large moves.

Short Put Condor (2.49):
    Sell 1 K1 put, buy 1 K2 put, buy 1 K3 put, sell 1 K4 put.
    Opposite of long put condor.

Long Iron Condor (2.50):
    Buy 1 K1 put, sell 1 K2 put, sell 1 K3 call, buy 1 K4 call.
    Net credit; profits from range-bound market.  Equivalent to a
    short strangle with protective wings.

Short Iron Condor (2.51):
    Sell 1 K1 put, buy 1 K2 put, buy 1 K3 call, sell 1 K4 call.
    Net debit; profits from large moves.  Equivalent to a long strangle
    with sold wings.
"""

from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, OptionChain, Timeframe

from .helpers import (
    build_signal,
    find_nearest_to_target,
    get_underlying_price,
    is_high_iv_environment,
    is_neutral_outlook,
    make_leg,
    make_option_symbol,
    mid_price,
    select_strikes_for_condor,
)

# ===================================================================
# 2.46  Long Call Condor
# ===================================================================


class LongCallCondorConfig(Config):
    underlying: str
    inner_offset: float = 0.03
    outer_offset: float = 0.06


class LongCallCondor(Strategy[LongCallCondorConfig]):
    """Long Call Condor (Section 2.46).

    Legs:
        1. Long 1 call at K1   (ratio=1)
        2. Short 1 call at K2  (ratio=1)
        3. Short 1 call at K3  (ratio=1)
        4. Long 1 call at K4   (ratio=1)

    K1 < K2 < K3 < K4.  Entry: neutral, range-bound.
    """

    name = "Long Call Condor"
    asset_classes = [AssetClass.OPTION]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        chain: OptionChain | None = kwargs.get("option_chain")
        if chain is None:
            return []
        spot = get_underlying_price(data, self.config.underlying)
        if spot is None:
            return []

        if not is_neutral_outlook(data, self.config.underlying, threshold=0.05):
            return []

        k1, k2, k3, k4 = select_strikes_for_condor(
            chain, spot, "call", self.config.inner_offset, self.config.outer_offset
        )
        if k1 is None or k2 is None or k3 is None or k4 is None:
            return []
        if not (k1.strike < k2.strike < k3.strike < k4.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1),
                SignalType.LONG,
                price_target=mid_price(k1),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2),
                SignalType.SHORT,
                price_target=mid_price(k2),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3),
                SignalType.SHORT,
                price_target=mid_price(k3),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k4),
                SignalType.LONG,
                price_target=mid_price(k4),
            ),
        ]
        net_debit = mid_price(k1) - mid_price(k2) - mid_price(k3) + mid_price(k4)
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "long_call_condor",
                    "K1": k1.strike,
                    "K2": k2.strike,
                    "K3": k3.strike,
                    "K4": k4.strike,
                    "net_debit": net_debit,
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


# ===================================================================
# 2.47  Long Put Condor
# ===================================================================


class LongPutCondorConfig(Config):
    underlying: str
    inner_offset: float = 0.03
    outer_offset: float = 0.06


class LongPutCondor(Strategy[LongPutCondorConfig]):
    """Long Put Condor (Section 2.47).

    Legs:
        1. Long 1 put at K1   (ratio=1)
        2. Short 1 put at K2  (ratio=1)
        3. Short 1 put at K3  (ratio=1)
        4. Long 1 put at K4   (ratio=1)

    K1 < K2 < K3 < K4.  Entry: neutral, range-bound.
    """

    name = "Long Put Condor"
    asset_classes = [AssetClass.OPTION]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        chain: OptionChain | None = kwargs.get("option_chain")
        if chain is None:
            return []
        spot = get_underlying_price(data, self.config.underlying)
        if spot is None:
            return []

        if not is_neutral_outlook(data, self.config.underlying, threshold=0.05):
            return []

        k1, k2, k3, k4 = select_strikes_for_condor(
            chain, spot, "put", self.config.inner_offset, self.config.outer_offset
        )
        if k1 is None or k2 is None or k3 is None or k4 is None:
            return []
        if not (k1.strike < k2.strike < k3.strike < k4.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1),
                SignalType.LONG,
                price_target=mid_price(k1),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2),
                SignalType.SHORT,
                price_target=mid_price(k2),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3),
                SignalType.SHORT,
                price_target=mid_price(k3),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k4),
                SignalType.LONG,
                price_target=mid_price(k4),
            ),
        ]
        net_debit = mid_price(k1) - mid_price(k2) - mid_price(k3) + mid_price(k4)
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "long_put_condor",
                    "K1": k1.strike,
                    "K2": k2.strike,
                    "K3": k3.strike,
                    "K4": k4.strike,
                    "net_debit": net_debit,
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


# ===================================================================
# 2.48  Short Call Condor
# ===================================================================


class ShortCallCondorConfig(Config):
    underlying: str
    inner_offset: float = 0.03
    outer_offset: float = 0.06


class ShortCallCondor(Strategy[ShortCallCondorConfig]):
    """Short Call Condor (Section 2.48).

    Legs:
        1. Short 1 call at K1  (ratio=1)
        2. Long 1 call at K2   (ratio=1)
        3. Long 1 call at K3   (ratio=1)
        4. Short 1 call at K4  (ratio=1)

    K1 < K2 < K3 < K4.  Entry: expect large move in either direction.
    """

    name = "Short Call Condor"
    asset_classes = [AssetClass.OPTION]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        chain: OptionChain | None = kwargs.get("option_chain")
        if chain is None:
            return []
        spot = get_underlying_price(data, self.config.underlying)
        if spot is None:
            return []

        k1, k2, k3, k4 = select_strikes_for_condor(
            chain, spot, "call", self.config.inner_offset, self.config.outer_offset
        )
        if k1 is None or k2 is None or k3 is None or k4 is None:
            return []
        if not (k1.strike < k2.strike < k3.strike < k4.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1),
                SignalType.SHORT,
                price_target=mid_price(k1),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2),
                SignalType.LONG,
                price_target=mid_price(k2),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3),
                SignalType.LONG,
                price_target=mid_price(k3),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k4),
                SignalType.SHORT,
                price_target=mid_price(k4),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.5,
                metadata={
                    "strategy": "short_call_condor",
                    "K1": k1.strike,
                    "K2": k2.strike,
                    "K3": k3.strike,
                    "K4": k4.strike,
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


# ===================================================================
# 2.49  Short Put Condor
# ===================================================================


class ShortPutCondorConfig(Config):
    underlying: str
    inner_offset: float = 0.03
    outer_offset: float = 0.06


class ShortPutCondor(Strategy[ShortPutCondorConfig]):
    """Short Put Condor (Section 2.49).

    Legs:
        1. Short 1 put at K1  (ratio=1)
        2. Long 1 put at K2   (ratio=1)
        3. Long 1 put at K3   (ratio=1)
        4. Short 1 put at K4  (ratio=1)

    K1 < K2 < K3 < K4.  Entry: expect large move.
    """

    name = "Short Put Condor"
    asset_classes = [AssetClass.OPTION]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        chain: OptionChain | None = kwargs.get("option_chain")
        if chain is None:
            return []
        spot = get_underlying_price(data, self.config.underlying)
        if spot is None:
            return []

        k1, k2, k3, k4 = select_strikes_for_condor(
            chain, spot, "put", self.config.inner_offset, self.config.outer_offset
        )
        if k1 is None or k2 is None or k3 is None or k4 is None:
            return []
        if not (k1.strike < k2.strike < k3.strike < k4.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1),
                SignalType.SHORT,
                price_target=mid_price(k1),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2),
                SignalType.LONG,
                price_target=mid_price(k2),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3),
                SignalType.LONG,
                price_target=mid_price(k3),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k4),
                SignalType.SHORT,
                price_target=mid_price(k4),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.5,
                metadata={
                    "strategy": "short_put_condor",
                    "K1": k1.strike,
                    "K2": k2.strike,
                    "K3": k3.strike,
                    "K4": k4.strike,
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


# ===================================================================
# 2.50  Long Iron Condor
# ===================================================================


class LongIronCondorConfig(Config):
    underlying: str
    inner_offset: float = 0.03
    outer_offset: float = 0.06
    iv_threshold: float = 0.5


class LongIronCondor(Strategy[LongIronCondorConfig]):
    """Long Iron Condor (Section 2.50).

    Legs:
        1. Long 1 put at K1    (OTM put wing)
        2. Short 1 put at K2   (closer to ATM)
        3. Short 1 call at K3  (closer to ATM)
        4. Long 1 call at K4   (OTM call wing)

    K1 < K2 < K3 < K4.  Net credit.  Equivalent to a short strangle
    at K2/K3 with protective wings at K1/K4.
    Entry: neutral, range-bound, high IV.
    """

    name = "Long Iron Condor"
    asset_classes = [AssetClass.OPTION]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        chain: OptionChain | None = kwargs.get("option_chain")
        if chain is None:
            return []
        spot = get_underlying_price(data, self.config.underlying)
        if spot is None:
            return []

        if not is_neutral_outlook(data, self.config.underlying, threshold=0.05):
            return []
        if not is_high_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []

        k1_put = find_nearest_to_target(
            chain, spot * (1 - self.config.outer_offset), "put"
        )
        k2_put = find_nearest_to_target(
            chain, spot * (1 - self.config.inner_offset), "put"
        )
        k3_call = find_nearest_to_target(
            chain, spot * (1 + self.config.inner_offset), "call"
        )
        k4_call = find_nearest_to_target(
            chain, spot * (1 + self.config.outer_offset), "call"
        )

        if k1_put is None or k2_put is None or k3_call is None or k4_call is None:
            return []
        if not (k1_put.strike < k2_put.strike <= k3_call.strike < k4_call.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1_put),
                SignalType.LONG,
                price_target=mid_price(k1_put),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2_put),
                SignalType.SHORT,
                price_target=mid_price(k2_put),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3_call),
                SignalType.SHORT,
                price_target=mid_price(k3_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k4_call),
                SignalType.LONG,
                price_target=mid_price(k4_call),
            ),
        ]
        net_credit = (
            mid_price(k2_put)
            + mid_price(k3_call)
            - mid_price(k1_put)
            - mid_price(k4_call)
        )
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.SHORT,
                legs=legs,
                strength=0.7,
                metadata={
                    "strategy": "long_iron_condor",
                    "K1": k1_put.strike,
                    "K2": k2_put.strike,
                    "K3": k3_call.strike,
                    "K4": k4_call.strike,
                    "net_credit": net_credit,
                    "spot": spot,
                },
            )
        ]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=252,
            need_options_chain=True,
        )


# ===================================================================
# 2.51  Short Iron Condor
# ===================================================================


class ShortIronCondorConfig(Config):
    underlying: str
    inner_offset: float = 0.03
    outer_offset: float = 0.06


class ShortIronCondor(Strategy[ShortIronCondorConfig]):
    """Short Iron Condor (Section 2.51).

    Legs:
        1. Short 1 put at K1   (OTM put wing)
        2. Long 1 put at K2    (closer to ATM)
        3. Long 1 call at K3   (closer to ATM)
        4. Short 1 call at K4  (OTM call wing)

    K1 < K2 < K3 < K4.  Net debit.  Equivalent to a long strangle
    at K2/K3 with sold wings at K1/K4.
    Entry: expect large move; low IV preferred.
    """

    name = "Short Iron Condor"
    asset_classes = [AssetClass.OPTION]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        chain: OptionChain | None = kwargs.get("option_chain")
        if chain is None:
            return []
        spot = get_underlying_price(data, self.config.underlying)
        if spot is None:
            return []

        k1_put = find_nearest_to_target(
            chain, spot * (1 - self.config.outer_offset), "put"
        )
        k2_put = find_nearest_to_target(
            chain, spot * (1 - self.config.inner_offset), "put"
        )
        k3_call = find_nearest_to_target(
            chain, spot * (1 + self.config.inner_offset), "call"
        )
        k4_call = find_nearest_to_target(
            chain, spot * (1 + self.config.outer_offset), "call"
        )

        if k1_put is None or k2_put is None or k3_call is None or k4_call is None:
            return []
        if not (k1_put.strike < k2_put.strike <= k3_call.strike < k4_call.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1_put),
                SignalType.SHORT,
                price_target=mid_price(k1_put),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2_put),
                SignalType.LONG,
                price_target=mid_price(k2_put),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3_call),
                SignalType.LONG,
                price_target=mid_price(k3_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k4_call),
                SignalType.SHORT,
                price_target=mid_price(k4_call),
            ),
        ]
        net_debit = (
            mid_price(k2_put)
            + mid_price(k3_call)
            - mid_price(k1_put)
            - mid_price(k4_call)
        )
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "short_iron_condor",
                    "K1": k1_put.strike,
                    "K2": k2_put.strike,
                    "K3": k3_call.strike,
                    "K4": k4_call.strike,
                    "net_debit": net_debit,
                    "spot": spot,
                },
            )
        ]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=252,
            need_options_chain=True,
        )

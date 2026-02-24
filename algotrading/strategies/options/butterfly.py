"""Butterfly spread strategies (2.40 - 2.45).

Long Call Butterfly (2.40):
    Buy 1 K1 call, sell 2 K2 calls, buy 1 K3 call.  K2 = (K1+K3)/2.
    Max profit at K2; limited risk.  Neutral strategy.

Modified Call Butterfly (2.40.1):
    Variation where the body strike is shifted (K2 != midpoint).
    Allows skewing the P/L profile for a directional bias.

Long Put Butterfly (2.41):
    Buy 1 K1 put, sell 2 K2 puts, buy 1 K3 put.
    Same payoff as call butterfly (via put-call parity).

Modified Put Butterfly (2.41.1):
    Variation with shifted body strike for directional bias.

Short Call Butterfly (2.42):
    Sell 1 K1 call, buy 2 K2 calls, sell 1 K3 call.
    Opposite of long call butterfly; profits from large moves.

Short Put Butterfly (2.43):
    Sell 1 K1 put, buy 2 K2 puts, sell 1 K3 put.
    Opposite of long put butterfly.

Long Iron Butterfly (2.44):
    Buy 1 K1 put, sell 1 K2 put, sell 1 K2 call, buy 1 K3 call.
    Net credit; profits from range-bound market (equivalent to
    short straddle with protective wings).

Short Iron Butterfly (2.45):
    Sell 1 K1 put, buy 1 K2 put, buy 1 K2 call, sell 1 K3 call.
    Net debit; profits from large moves (equivalent to long straddle
    with sold wings).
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
    select_strikes_for_butterfly,
)

# ===================================================================
# 2.40  Long Call Butterfly
# ===================================================================


class LongCallButterflyConfig(Config):
    underlying: str
    wing_offset: float = 0.05


class LongCallButterfly(Strategy[LongCallButterflyConfig]):
    """Long Call Butterfly (Section 2.40).

    Legs:
        1. Long 1 call at K1   (lower wing)
        2. Short 2 calls at K2 (body)
        3. Long 1 call at K3   (upper wing)

    K1 < K2 < K3;  K2 = (K1 + K3) / 2.
    Entry: neutral outlook, range-bound; moderate to high IV.
    """

    name = "Long Call Butterfly"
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

        if not is_neutral_outlook(data, self.config.underlying, threshold=0.04):
            return []

        k1, k2, k3 = select_strikes_for_butterfly(
            chain, spot, "call", self.config.wing_offset
        )
        if k1 is None or k2 is None or k3 is None:
            return []
        if not (k1.strike < k2.strike < k3.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1),
                SignalType.LONG,
                ratio=1.0,
                price_target=mid_price(k1),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2),
                SignalType.SHORT,
                ratio=2.0,
                price_target=mid_price(k2),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3),
                SignalType.LONG,
                ratio=1.0,
                price_target=mid_price(k3),
            ),
        ]
        net_debit = mid_price(k1) - 2 * mid_price(k2) + mid_price(k3)
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "long_call_butterfly",
                    "K1": k1.strike,
                    "K2": k2.strike,
                    "K3": k3.strike,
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
# 2.40.1  Modified Call Butterfly
# ===================================================================


class ModifiedCallButterflyConfig(Config):
    underlying: str
    wing_offset: float = 0.05
    body_bias: float = 0.02


class ModifiedCallButterfly(Strategy[ModifiedCallButterflyConfig]):
    """Modified Call Butterfly (Section 2.40.1).

    Legs:
        1. Long 1 call at K1   (lower wing)
        2. Short 2 calls at K2 (body -- shifted towards K3)
        3. Long 1 call at K3   (upper wing)

    K2 is NOT at the midpoint of K1-K3, allowing directional bias.
    body_bias > 0 shifts K2 upward (bullish), < 0 shifts K2 downward (bearish).
    """

    name = "Modified Call Butterfly"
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

        k1 = find_nearest_to_target(chain, spot * (1 - self.config.wing_offset), "call")
        k2 = find_nearest_to_target(chain, spot * (1 + self.config.body_bias), "call")
        k3 = find_nearest_to_target(chain, spot * (1 + self.config.wing_offset), "call")
        if k1 is None or k2 is None or k3 is None:
            return []
        if not (k1.strike < k2.strike < k3.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1),
                SignalType.LONG,
                ratio=1.0,
                price_target=mid_price(k1),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2),
                SignalType.SHORT,
                ratio=2.0,
                price_target=mid_price(k2),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3),
                SignalType.LONG,
                ratio=1.0,
                price_target=mid_price(k3),
            ),
        ]
        net_debit = mid_price(k1) - 2 * mid_price(k2) + mid_price(k3)
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.5,
                metadata={
                    "strategy": "modified_call_butterfly",
                    "K1": k1.strike,
                    "K2": k2.strike,
                    "K3": k3.strike,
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
# 2.41  Long Put Butterfly
# ===================================================================


class LongPutButterflyConfig(Config):
    underlying: str
    wing_offset: float = 0.05


class LongPutButterfly(Strategy[LongPutButterflyConfig]):
    """Long Put Butterfly (Section 2.41).

    Legs:
        1. Long 1 put at K1   (lower wing)
        2. Short 2 puts at K2 (body)
        3. Long 1 put at K3   (upper wing)

    K1 < K2 < K3.  Identical payoff to long call butterfly.
    Entry: neutral outlook, range-bound.
    """

    name = "Long Put Butterfly"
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

        if not is_neutral_outlook(data, self.config.underlying, threshold=0.04):
            return []

        k1, k2, k3 = select_strikes_for_butterfly(
            chain, spot, "put", self.config.wing_offset
        )
        if k1 is None or k2 is None or k3 is None:
            return []
        if not (k1.strike < k2.strike < k3.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1),
                SignalType.LONG,
                ratio=1.0,
                price_target=mid_price(k1),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2),
                SignalType.SHORT,
                ratio=2.0,
                price_target=mid_price(k2),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3),
                SignalType.LONG,
                ratio=1.0,
                price_target=mid_price(k3),
            ),
        ]
        net_debit = mid_price(k1) - 2 * mid_price(k2) + mid_price(k3)
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "long_put_butterfly",
                    "K1": k1.strike,
                    "K2": k2.strike,
                    "K3": k3.strike,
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
# 2.41.1  Modified Put Butterfly
# ===================================================================


class ModifiedPutButterflyConfig(Config):
    underlying: str
    wing_offset: float = 0.05
    body_bias: float = -0.02


class ModifiedPutButterfly(Strategy[ModifiedPutButterflyConfig]):
    """Modified Put Butterfly (Section 2.41.1).

    Legs:
        1. Long 1 put at K1   (lower wing)
        2. Short 2 puts at K2 (body -- shifted for directional bias)
        3. Long 1 put at K3   (upper wing)

    K2 is shifted from the midpoint of K1-K3.
    body_bias < 0 shifts K2 downward (bearish), > 0 shifts upward (bullish).
    """

    name = "Modified Put Butterfly"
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

        k1 = find_nearest_to_target(chain, spot * (1 - self.config.wing_offset), "put")
        k2 = find_nearest_to_target(chain, spot * (1 + self.config.body_bias), "put")
        k3 = find_nearest_to_target(chain, spot * (1 + self.config.wing_offset), "put")
        if k1 is None or k2 is None or k3 is None:
            return []
        if not (k1.strike < k2.strike < k3.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1),
                SignalType.LONG,
                ratio=1.0,
                price_target=mid_price(k1),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2),
                SignalType.SHORT,
                ratio=2.0,
                price_target=mid_price(k2),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3),
                SignalType.LONG,
                ratio=1.0,
                price_target=mid_price(k3),
            ),
        ]
        net_debit = mid_price(k1) - 2 * mid_price(k2) + mid_price(k3)
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.5,
                metadata={
                    "strategy": "modified_put_butterfly",
                    "K1": k1.strike,
                    "K2": k2.strike,
                    "K3": k3.strike,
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
# 2.42  Short Call Butterfly
# ===================================================================


class ShortCallButterflyConfig(Config):
    underlying: str
    wing_offset: float = 0.05


class ShortCallButterfly(Strategy[ShortCallButterflyConfig]):
    """Short Call Butterfly (Section 2.42).

    Legs:
        1. Short 1 call at K1  (lower wing)
        2. Long 2 calls at K2  (body)
        3. Short 1 call at K3  (upper wing)

    Opposite of long call butterfly.  Profits from a large move
    in either direction.
    Entry: expect high volatility; low IV preferred for cheapness.
    """

    name = "Short Call Butterfly"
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

        k1, k2, k3 = select_strikes_for_butterfly(
            chain, spot, "call", self.config.wing_offset
        )
        if k1 is None or k2 is None or k3 is None:
            return []
        if not (k1.strike < k2.strike < k3.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1),
                SignalType.SHORT,
                ratio=1.0,
                price_target=mid_price(k1),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2),
                SignalType.LONG,
                ratio=2.0,
                price_target=mid_price(k2),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3),
                SignalType.SHORT,
                ratio=1.0,
                price_target=mid_price(k3),
            ),
        ]
        net_credit = mid_price(k1) - 2 * mid_price(k2) + mid_price(k3)
        # Note: for short butterfly net_credit is typically negative (received)
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.5,
                metadata={
                    "strategy": "short_call_butterfly",
                    "K1": k1.strike,
                    "K2": k2.strike,
                    "K3": k3.strike,
                    "net_credit": -net_credit,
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
# 2.43  Short Put Butterfly
# ===================================================================


class ShortPutButterflyConfig(Config):
    underlying: str
    wing_offset: float = 0.05


class ShortPutButterfly(Strategy[ShortPutButterflyConfig]):
    """Short Put Butterfly (Section 2.43).

    Legs:
        1. Short 1 put at K1  (lower wing)
        2. Long 2 puts at K2  (body)
        3. Short 1 put at K3  (upper wing)

    Opposite of long put butterfly.  Profits from a large move.
    """

    name = "Short Put Butterfly"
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

        k1, k2, k3 = select_strikes_for_butterfly(
            chain, spot, "put", self.config.wing_offset
        )
        if k1 is None or k2 is None or k3 is None:
            return []
        if not (k1.strike < k2.strike < k3.strike):
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1),
                SignalType.SHORT,
                ratio=1.0,
                price_target=mid_price(k1),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2),
                SignalType.LONG,
                ratio=2.0,
                price_target=mid_price(k2),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3),
                SignalType.SHORT,
                ratio=1.0,
                price_target=mid_price(k3),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.5,
                metadata={
                    "strategy": "short_put_butterfly",
                    "K1": k1.strike,
                    "K2": k2.strike,
                    "K3": k3.strike,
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
# 2.44  Long Iron Butterfly
# ===================================================================


class LongIronButterflyConfig(Config):
    underlying: str
    wing_offset: float = 0.05
    iv_threshold: float = 0.5


class LongIronButterfly(Strategy[LongIronButterflyConfig]):
    """Long Iron Butterfly (Section 2.44).

    Legs:
        1. Long 1 put at K1   (lower wing)
        2. Short 1 put at K2  (body)
        3. Short 1 call at K2 (body -- same strike)
        4. Long 1 call at K3  (upper wing)

    Entered for a net credit.  Equivalent to a short straddle at K2
    with protective wings at K1 and K3.
    Entry: neutral, range-bound, high IV.
    """

    name = "Long Iron Butterfly"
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

        if not is_neutral_outlook(data, self.config.underlying, threshold=0.04):
            return []
        if not is_high_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []

        k2_call = find_nearest_to_target(chain, spot, "call")
        k2_put = find_nearest_to_target(chain, spot, "put")
        k1_put = find_nearest_to_target(
            chain, spot * (1 - self.config.wing_offset), "put"
        )
        k3_call = find_nearest_to_target(
            chain, spot * (1 + self.config.wing_offset), "call"
        )

        if k1_put is None or k2_put is None or k2_call is None or k3_call is None:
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
                make_option_symbol(self.config.underlying, k2_call),
                SignalType.SHORT,
                price_target=mid_price(k2_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3_call),
                SignalType.LONG,
                price_target=mid_price(k3_call),
            ),
        ]
        net_credit = (
            mid_price(k2_put)
            + mid_price(k2_call)
            - mid_price(k1_put)
            - mid_price(k3_call)
        )
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.SHORT,
                legs=legs,
                strength=0.7,
                metadata={
                    "strategy": "long_iron_butterfly",
                    "K1": k1_put.strike,
                    "K2": k2_call.strike,
                    "K3": k3_call.strike,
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
# 2.45  Short Iron Butterfly
# ===================================================================


class ShortIronButterflyConfig(Config):
    underlying: str
    wing_offset: float = 0.05


class ShortIronButterfly(Strategy[ShortIronButterflyConfig]):
    """Short Iron Butterfly (Section 2.45).

    Legs:
        1. Short 1 put at K1  (lower wing)
        2. Long 1 put at K2   (body)
        3. Long 1 call at K2  (body -- same strike)
        4. Short 1 call at K3 (upper wing)

    Entered for a net debit.  Equivalent to a long straddle at K2
    with sold wings at K1 and K3.
    Entry: expect big move; low IV preferred.
    """

    name = "Short Iron Butterfly"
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

        k2_call = find_nearest_to_target(chain, spot, "call")
        k2_put = find_nearest_to_target(chain, spot, "put")
        k1_put = find_nearest_to_target(
            chain, spot * (1 - self.config.wing_offset), "put"
        )
        k3_call = find_nearest_to_target(
            chain, spot * (1 + self.config.wing_offset), "call"
        )

        if k1_put is None or k2_put is None or k2_call is None or k3_call is None:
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
                make_option_symbol(self.config.underlying, k2_call),
                SignalType.LONG,
                price_target=mid_price(k2_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k3_call),
                SignalType.SHORT,
                price_target=mid_price(k3_call),
            ),
        ]
        net_debit = (
            mid_price(k2_put)
            + mid_price(k2_call)
            - mid_price(k1_put)
            - mid_price(k3_call)
        )
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "short_iron_butterfly",
                    "K1": k1_put.strike,
                    "K2": k2_call.strike,
                    "K3": k3_call.strike,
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

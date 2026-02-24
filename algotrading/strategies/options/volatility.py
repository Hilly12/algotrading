"""Volatility strategies (2.22 - 2.35).

Long volatility strategies profit from large moves in either direction:
    Long Straddle (2.22), Long Strangle (2.23), Long Guts (2.24)

Short volatility strategies profit from time decay when the underlying
stays range-bound:
    Short Straddle (2.25), Short Strangle (2.26), Short Guts (2.27)

Synthetic straddles use the underlying plus options:
    Long Call Synthetic Straddle (2.28), Long Put Synthetic Straddle (2.29),
    Short Call Synthetic Straddle (2.30), Short Put Synthetic Straddle (2.31)

Covered short volatility combines stock + short options:
    Covered Short Straddle (2.32), Covered Short Strangle (2.33)

Directional volatility:
    Strap (2.34) -- bullish bias, Strip (2.35) -- bearish bias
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
    get_atm_strike,
    get_itm_call,
    get_itm_put,
    get_otm_call,
    get_otm_put,
    get_underlying_price,
    is_high_iv_environment,
    is_low_iv_environment,
    is_neutral_outlook,
    make_leg,
    make_option_symbol,
    mid_price,
)

# ===================================================================
# 2.22  Long Straddle
# ===================================================================


class LongStraddleConfig(Config):
    underlying: str
    iv_threshold: float = 0.3


class LongStraddle(Strategy[LongStraddleConfig]):
    """Long Straddle (Section 2.22).

    Legs:
        1. Long ATM call  (ratio=1)
        2. Long ATM put   (ratio=1)

    Same strike, same expiry.  Profits from a large move in either
    direction.  Entry: expect high volatility; prefer low current IV
    (cheap premium).
    """

    name = "Long Straddle"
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

        # Prefer buying vol when IV is low
        if self.config.iv_threshold < 1.0 and not is_low_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []

        atm_call = get_atm_strike(chain, spot, "call")
        atm_put = find_nearest_to_target(
            chain, atm_call.strike if atm_call else spot, "put"
        )
        if atm_call is None or atm_put is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.LONG,
                price_target=mid_price(atm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, atm_put),
                SignalType.LONG,
                price_target=mid_price(atm_put),
            ),
        ]
        total_premium = mid_price(atm_call) + mid_price(atm_put)
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.7,
                metadata={
                    "strategy": "long_straddle",
                    "strike": atm_call.strike,
                    "total_premium": total_premium,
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
# 2.23  Long Strangle
# ===================================================================


class LongStrangleConfig(Config):
    underlying: str
    offset: float = 0.03
    iv_threshold: float = 0.3


class LongStrangle(Strategy[LongStrangleConfig]):
    """Long Strangle (Section 2.23).

    Legs:
        1. Long OTM call  (ratio=1)
        2. Long OTM put   (ratio=1)

    Different strikes (call strike > put strike), same expiry.
    Cheaper than a straddle; requires a larger move to profit.
    Entry: expect high volatility; prefer low IV.
    """

    name = "Long Strangle"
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

        if self.config.iv_threshold < 1.0 and not is_low_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []

        otm_call = get_otm_call(chain, spot, offset=self.config.offset)
        otm_put = get_otm_put(chain, spot, offset=self.config.offset)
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
                SignalType.LONG,
                price_target=mid_price(otm_put),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "long_strangle",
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
            lookback_days=252,
            need_options_chain=True,
        )


# ===================================================================
# 2.24  Long Guts
# ===================================================================


class LongGutsConfig(Config):
    underlying: str
    offset: float = 0.03


class LongGuts(Strategy[LongGutsConfig]):
    """Long Guts (Section 2.24).

    Legs:
        1. Long ITM call  (ratio=1)
        2. Long ITM put   (ratio=1)

    Both options are in-the-money. More expensive than a straddle.
    Profits from a large move in either direction.
    Entry: expect very high realised volatility.
    """

    name = "Long Guts"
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

        itm_call = get_itm_call(chain, spot, offset=self.config.offset)
        itm_put = get_itm_put(chain, spot, offset=self.config.offset)
        if itm_call is None or itm_put is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, itm_call),
                SignalType.LONG,
                price_target=mid_price(itm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, itm_put),
                SignalType.LONG,
                price_target=mid_price(itm_put),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "long_guts",
                    "call_strike": itm_call.strike,
                    "put_strike": itm_put.strike,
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
# 2.25  Short Straddle
# ===================================================================


class ShortStraddleConfig(Config):
    underlying: str
    iv_threshold: float = 0.5


class ShortStraddle(Strategy[ShortStraddleConfig]):
    """Short Straddle (Section 2.25).

    Legs:
        1. Short ATM call  (ratio=1)
        2. Short ATM put   (ratio=1)

    Same strike, same expiry.  Profits from time decay when the
    underlying stays near the strike.
    Entry: neutral outlook, high IV (expensive premium to sell).
    """

    name = "Short Straddle"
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

        if not is_high_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []
        if not is_neutral_outlook(data, self.config.underlying):
            return []

        atm_call = get_atm_strike(chain, spot, "call")
        atm_put = find_nearest_to_target(
            chain, atm_call.strike if atm_call else spot, "put"
        )
        if atm_call is None or atm_put is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.SHORT,
                price_target=mid_price(atm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, atm_put),
                SignalType.SHORT,
                price_target=mid_price(atm_put),
            ),
        ]
        total_credit = mid_price(atm_call) + mid_price(atm_put)
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.SHORT,
                legs=legs,
                strength=0.7,
                metadata={
                    "strategy": "short_straddle",
                    "strike": atm_call.strike,
                    "total_credit": total_credit,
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
# 2.26  Short Strangle
# ===================================================================


class ShortStrangleConfig(Config):
    underlying: str
    offset: float = 0.05
    iv_threshold: float = 0.5


class ShortStrangle(Strategy[ShortStrangleConfig]):
    """Short Strangle (Section 2.26).

    Legs:
        1. Short OTM call  (ratio=1)
        2. Short OTM put   (ratio=1)

    Different strikes. Wider profit zone than short straddle but less
    premium collected.
    Entry: neutral outlook, high IV.
    """

    name = "Short Strangle"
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

        if not is_high_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []
        if not is_neutral_outlook(data, self.config.underlying):
            return []

        otm_call = get_otm_call(chain, spot, offset=self.config.offset)
        otm_put = get_otm_put(chain, spot, offset=self.config.offset)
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
                SignalType.SHORT,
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
                    "strategy": "short_strangle",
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
            lookback_days=252,
            need_options_chain=True,
        )


# ===================================================================
# 2.27  Short Guts
# ===================================================================


class ShortGutsConfig(Config):
    underlying: str
    offset: float = 0.03
    iv_threshold: float = 0.5


class ShortGuts(Strategy[ShortGutsConfig]):
    """Short Guts (Section 2.27).

    Legs:
        1. Short ITM call  (ratio=1)
        2. Short ITM put   (ratio=1)

    Both options are in-the-money.  Collects more premium than a short
    straddle but has higher margin requirements.
    Entry: neutral outlook, high IV.
    """

    name = "Short Guts"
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

        if not is_high_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []
        if not is_neutral_outlook(data, self.config.underlying):
            return []

        itm_call = get_itm_call(chain, spot, offset=self.config.offset)
        itm_put = get_itm_put(chain, spot, offset=self.config.offset)
        if itm_call is None or itm_put is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, itm_call),
                SignalType.SHORT,
                price_target=mid_price(itm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, itm_put),
                SignalType.SHORT,
                price_target=mid_price(itm_put),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.SHORT,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "short_guts",
                    "call_strike": itm_call.strike,
                    "put_strike": itm_put.strike,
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
# 2.28  Long Call Synthetic Straddle
# ===================================================================


class LongCallSyntheticStraddleConfig(Config):
    underlying: str


class LongCallSyntheticStraddle(Strategy[LongCallSyntheticStraddleConfig]):
    """Long Call Synthetic Straddle (Section 2.28).

    Legs:
        1. Short underlying stock  (ratio=1, delta-neutral hedge)
        2. Long 2 ATM calls        (ratio=2)

    Equivalent to a long straddle constructed with stock + calls.
    Entry: expect large move; low IV preferred.
    """

    name = "Long Call Synthetic Straddle"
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

        atm_call = get_atm_strike(chain, spot, "call")
        if atm_call is None:
            return []

        legs = [
            make_leg(self.config.underlying, SignalType.SHORT, ratio=1.0),
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.LONG,
                ratio=2.0,
                price_target=mid_price(atm_call),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "long_call_synthetic_straddle",
                    "strike": atm_call.strike,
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
# 2.29  Long Put Synthetic Straddle
# ===================================================================


class LongPutSyntheticStraddleConfig(Config):
    underlying: str


class LongPutSyntheticStraddle(Strategy[LongPutSyntheticStraddleConfig]):
    """Long Put Synthetic Straddle (Section 2.29).

    Legs:
        1. Long underlying stock   (ratio=1, delta-neutral hedge)
        2. Long 2 ATM puts         (ratio=2)

    Equivalent to a long straddle constructed with stock + puts.
    Entry: expect large move; low IV preferred.
    """

    name = "Long Put Synthetic Straddle"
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

        atm_put = get_atm_strike(chain, spot, "put")
        if atm_put is None:
            return []

        legs = [
            make_leg(self.config.underlying, SignalType.LONG, ratio=1.0),
            make_leg(
                make_option_symbol(self.config.underlying, atm_put),
                SignalType.LONG,
                ratio=2.0,
                price_target=mid_price(atm_put),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "long_put_synthetic_straddle",
                    "strike": atm_put.strike,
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
# 2.30  Short Call Synthetic Straddle
# ===================================================================


class ShortCallSyntheticStraddleConfig(Config):
    underlying: str
    iv_threshold: float = 0.5


class ShortCallSyntheticStraddle(Strategy[ShortCallSyntheticStraddleConfig]):
    """Short Call Synthetic Straddle (Section 2.30).

    Legs:
        1. Long underlying stock    (ratio=1)
        2. Short 2 ATM calls        (ratio=2)

    Mirror of 2.28; profits from range-bound market.
    Entry: neutral outlook, high IV.
    """

    name = "Short Call Synthetic Straddle"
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

        if not is_high_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []

        atm_call = get_atm_strike(chain, spot, "call")
        if atm_call is None:
            return []

        legs = [
            make_leg(self.config.underlying, SignalType.LONG, ratio=1.0),
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.SHORT,
                ratio=2.0,
                price_target=mid_price(atm_call),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.SHORT,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "short_call_synthetic_straddle",
                    "strike": atm_call.strike,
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
# 2.31  Short Put Synthetic Straddle
# ===================================================================


class ShortPutSyntheticStraddleConfig(Config):
    underlying: str
    iv_threshold: float = 0.5


class ShortPutSyntheticStraddle(Strategy[ShortPutSyntheticStraddleConfig]):
    """Short Put Synthetic Straddle (Section 2.31).

    Legs:
        1. Short underlying stock   (ratio=1)
        2. Short 2 ATM puts         (ratio=2)

    Mirror of 2.29; profits from range-bound market.
    Entry: neutral outlook, high IV.
    """

    name = "Short Put Synthetic Straddle"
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

        if not is_high_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []

        atm_put = get_atm_strike(chain, spot, "put")
        if atm_put is None:
            return []

        legs = [
            make_leg(self.config.underlying, SignalType.SHORT, ratio=1.0),
            make_leg(
                make_option_symbol(self.config.underlying, atm_put),
                SignalType.SHORT,
                ratio=2.0,
                price_target=mid_price(atm_put),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.SHORT,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "short_put_synthetic_straddle",
                    "strike": atm_put.strike,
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
# 2.32  Covered Short Straddle
# ===================================================================


class CoveredShortStraddleConfig(Config):
    underlying: str
    iv_threshold: float = 0.5


class CoveredShortStraddle(Strategy[CoveredShortStraddleConfig]):
    """Covered Short Straddle (Section 2.32).

    Legs:
        1. Long underlying stock   (ratio=1)
        2. Short ATM call           (ratio=1)
        3. Short ATM put            (ratio=1)

    Combines a covered call with a naked short put. Higher premium
    than a covered call alone but also higher risk.
    Entry: neutral / mildly bullish, high IV.
    """

    name = "Covered Short Straddle"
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

        if not is_high_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []

        atm_call = get_atm_strike(chain, spot, "call")
        atm_put = find_nearest_to_target(
            chain, atm_call.strike if atm_call else spot, "put"
        )
        if atm_call is None or atm_put is None:
            return []

        legs = [
            make_leg(self.config.underlying, SignalType.LONG, ratio=1.0),
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.SHORT,
                price_target=mid_price(atm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, atm_put),
                SignalType.SHORT,
                price_target=mid_price(atm_put),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "covered_short_straddle",
                    "strike": atm_call.strike,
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
# 2.33  Covered Short Strangle
# ===================================================================


class CoveredShortStrangleConfig(Config):
    underlying: str
    offset: float = 0.05
    iv_threshold: float = 0.5


class CoveredShortStrangle(Strategy[CoveredShortStrangleConfig]):
    """Covered Short Strangle (Section 2.33).

    Legs:
        1. Long underlying stock   (ratio=1)
        2. Short OTM call           (ratio=1)
        3. Short OTM put            (ratio=1)

    Wider breakeven zone than covered short straddle.
    Entry: neutral / mildly bullish, high IV.
    """

    name = "Covered Short Strangle"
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

        if not is_high_iv_environment(
            chain, data, self.config.underlying, threshold=self.config.iv_threshold
        ):
            return []

        otm_call = get_otm_call(chain, spot, offset=self.config.offset)
        otm_put = get_otm_put(chain, spot, offset=self.config.offset)
        if otm_call is None or otm_put is None:
            return []

        legs = [
            make_leg(self.config.underlying, SignalType.LONG, ratio=1.0),
            make_leg(
                make_option_symbol(self.config.underlying, otm_call),
                SignalType.SHORT,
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
                strength=0.6,
                metadata={
                    "strategy": "covered_short_strangle",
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
            lookback_days=252,
            need_options_chain=True,
        )


# ===================================================================
# 2.34  Strap
# ===================================================================


class StrapConfig(Config):
    underlying: str


class Strap(Strategy[StrapConfig]):
    """Strap (Section 2.34).

    Legs:
        1. Long 2 ATM calls  (ratio=2)
        2. Long 1 ATM put    (ratio=1)

    Same strike, same expiry.  Bullish variant of a long straddle --
    profits more from an upside move (2x call exposure).
    Entry: expect large move with bullish bias; low IV preferred.
    """

    name = "Strap"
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

        atm_call = get_atm_strike(chain, spot, "call")
        atm_put = find_nearest_to_target(
            chain, atm_call.strike if atm_call else spot, "put"
        )
        if atm_call is None or atm_put is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.LONG,
                ratio=2.0,
                price_target=mid_price(atm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, atm_put),
                SignalType.LONG,
                ratio=1.0,
                price_target=mid_price(atm_put),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={"strategy": "strap", "strike": atm_call.strike, "spot": spot},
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
# 2.35  Strip
# ===================================================================


class StripConfig(Config):
    underlying: str


class Strip(Strategy[StripConfig]):
    """Strip (Section 2.35).

    Legs:
        1. Long 1 ATM call  (ratio=1)
        2. Long 2 ATM puts  (ratio=2)

    Same strike, same expiry.  Bearish variant of a long straddle --
    profits more from a downside move (2x put exposure).
    Entry: expect large move with bearish bias; low IV preferred.
    """

    name = "Strip"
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

        atm_call = get_atm_strike(chain, spot, "call")
        atm_put = find_nearest_to_target(
            chain, atm_call.strike if atm_call else spot, "put"
        )
        if atm_call is None or atm_put is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.LONG,
                ratio=1.0,
                price_target=mid_price(atm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, atm_put),
                SignalType.LONG,
                ratio=2.0,
                price_target=mid_price(atm_put),
            ),
        ]
        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={"strategy": "strip", "strike": atm_call.strike, "spot": spot},
            )
        ]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=252,
            need_options_chain=True,
        )

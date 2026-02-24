"""Collar and seagull strategies (2.53 - 2.57).

Collar (2.53):
    Long stock + long OTM put + short OTM call.
    Limits both downside and upside; low-cost or zero-cost hedge.

Bullish Short Seagull (2.54):
    Long stock + bull call spread + short OTM put.
    Or equivalently: long OTM call, short ATM call, short OTM put.
    Bullish bias with limited upside; short put finances the call.

Bearish Long Seagull (2.55):
    Short stock + bear put spread + long OTM call.
    Or equivalently: long OTM put, short ATM put, long OTM call.
    Bearish bias with limited downside profit; long call hedges upside risk.

Bearish Short Seagull (2.56):
    Short stock + bear put spread + short OTM call.
    Or equivalently: long ATM put, short OTM put, short OTM call.
    Bearish bias; the short call and short put finance the long put.

Bullish Long Seagull (2.57):
    Long stock + bull call spread + long OTM put.
    Or equivalently: long ATM call, short OTM call, long OTM put.
    Bullish bias with downside protection from the long put.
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

# ===================================================================
# 2.53  Collar
# ===================================================================


class CollarConfig(Config):
    underlying: str
    put_offset: float = 0.05
    call_offset: float = 0.05


class Collar(Strategy[CollarConfig]):
    """Collar (Section 2.53).

    Legs:
        1. Long underlying stock  (ratio=1)
        2. Long OTM put           (ratio=1, floor)
        3. Short OTM call         (ratio=1, cap)

    Entry: mildly bullish; want downside protection without paying
    full put premium (call premium offsets put cost).
    """

    name = "Collar"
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

        if not is_bullish_trend(data, self.config.underlying):
            return []

        otm_put = get_otm_put(chain, spot, offset=self.config.put_offset)
        otm_call = get_otm_call(chain, spot, offset=self.config.call_offset)
        if otm_put is None or otm_call is None:
            return []

        net_cost = mid_price(otm_put) - mid_price(otm_call)

        legs = [
            make_leg(self.config.underlying, SignalType.LONG, ratio=1.0),
            make_leg(
                make_option_symbol(self.config.underlying, otm_put),
                SignalType.LONG,
                price_target=mid_price(otm_put),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, otm_call),
                SignalType.SHORT,
                price_target=mid_price(otm_call),
            ),
        ]

        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.7,
                metadata={
                    "strategy": "collar",
                    "put_strike": otm_put.strike,
                    "call_strike": otm_call.strike,
                    "net_cost": net_cost,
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
# 2.54  Bullish Short Seagull
# ===================================================================


class BullishShortSeagullConfig(Config):
    underlying: str
    call_offset: float = 0.05
    put_offset: float = 0.05


class BullishShortSeagull(Strategy[BullishShortSeagullConfig]):
    """Bullish Short Seagull (Section 2.54).

    Legs:
        1. Long OTM call    (ratio=1)
        2. Short ATM call   (ratio=1)
        3. Short OTM put    (ratio=1)

    3-leg strategy.  The short ATM call and short OTM put finance the
    long OTM call.  Bullish bias; profits from moderate rise.
    Risk: stock decline below the short put strike.
    Entry: bullish outlook.
    """

    name = "Bullish Short Seagull"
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

        if not is_bullish_trend(data, self.config.underlying):
            return []

        otm_call = get_otm_call(chain, spot, offset=self.config.call_offset)
        atm_call = get_atm_strike(chain, spot, "call")
        otm_put = get_otm_put(chain, spot, offset=self.config.put_offset)

        if otm_call is None or atm_call is None or otm_put is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, otm_call),
                SignalType.LONG,
                price_target=mid_price(otm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.SHORT,
                price_target=mid_price(atm_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, otm_put),
                SignalType.SHORT,
                price_target=mid_price(otm_put),
            ),
        ]

        net_credit = mid_price(atm_call) + mid_price(otm_put) - mid_price(otm_call)

        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "bullish_short_seagull",
                    "otm_call_strike": otm_call.strike,
                    "atm_call_strike": atm_call.strike,
                    "otm_put_strike": otm_put.strike,
                    "net_credit": net_credit,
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
# 2.55  Bearish Long Seagull
# ===================================================================


class BearishLongSeagullConfig(Config):
    underlying: str
    put_offset: float = 0.05
    call_offset: float = 0.05


class BearishLongSeagull(Strategy[BearishLongSeagullConfig]):
    """Bearish Long Seagull (Section 2.55).

    Legs:
        1. Long OTM put     (ratio=1)
        2. Short ATM put    (ratio=1)
        3. Long OTM call    (ratio=1)

    3-leg strategy.  Bear put spread + long OTM call as upside hedge.
    Bearish bias with limited downside profit; the long call provides
    protection if the stock rallies.
    Entry: bearish outlook.
    """

    name = "Bearish Long Seagull"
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

        if not is_bearish_trend(data, self.config.underlying):
            return []

        otm_put = get_otm_put(chain, spot, offset=self.config.put_offset)
        atm_put = get_atm_strike(chain, spot, "put")
        otm_call = get_otm_call(chain, spot, offset=self.config.call_offset)

        if otm_put is None or atm_put is None or otm_call is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, otm_put),
                SignalType.LONG,
                price_target=mid_price(otm_put),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, atm_put),
                SignalType.SHORT,
                price_target=mid_price(atm_put),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, otm_call),
                SignalType.LONG,
                price_target=mid_price(otm_call),
            ),
        ]

        net_debit = mid_price(otm_put) + mid_price(otm_call) - mid_price(atm_put)

        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.SHORT,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "bearish_long_seagull",
                    "otm_put_strike": otm_put.strike,
                    "atm_put_strike": atm_put.strike,
                    "otm_call_strike": otm_call.strike,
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
# 2.56  Bearish Short Seagull
# ===================================================================


class BearishShortSeagullConfig(Config):
    underlying: str
    put_offset: float = 0.05
    call_offset: float = 0.05


class BearishShortSeagull(Strategy[BearishShortSeagullConfig]):
    """Bearish Short Seagull (Section 2.56).

    Legs:
        1. Long ATM put     (ratio=1)
        2. Short OTM put    (ratio=1)
        3. Short OTM call   (ratio=1)

    3-leg strategy.  Bear put spread (long ATM / short OTM put) +
    short OTM call to collect additional premium.
    Bearish bias; risk if the stock rallies above the short call strike.
    Entry: bearish outlook.
    """

    name = "Bearish Short Seagull"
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

        if not is_bearish_trend(data, self.config.underlying):
            return []

        atm_put = get_atm_strike(chain, spot, "put")
        otm_put = get_otm_put(chain, spot, offset=self.config.put_offset)
        otm_call = get_otm_call(chain, spot, offset=self.config.call_offset)

        if atm_put is None or otm_put is None or otm_call is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, atm_put),
                SignalType.LONG,
                price_target=mid_price(atm_put),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, otm_put),
                SignalType.SHORT,
                price_target=mid_price(otm_put),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, otm_call),
                SignalType.SHORT,
                price_target=mid_price(otm_call),
            ),
        ]

        net_cost = mid_price(atm_put) - mid_price(otm_put) - mid_price(otm_call)

        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.SHORT,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "bearish_short_seagull",
                    "atm_put_strike": atm_put.strike,
                    "otm_put_strike": otm_put.strike,
                    "otm_call_strike": otm_call.strike,
                    "net_cost": net_cost,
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
# 2.57  Bullish Long Seagull
# ===================================================================


class BullishLongSeagullConfig(Config):
    underlying: str
    call_offset: float = 0.05
    put_offset: float = 0.05


class BullishLongSeagull(Strategy[BullishLongSeagullConfig]):
    """Bullish Long Seagull (Section 2.57).

    Legs:
        1. Long ATM call    (ratio=1)
        2. Short OTM call   (ratio=1)
        3. Long OTM put     (ratio=1)

    3-leg strategy.  Bull call spread (long ATM / short OTM call) +
    long OTM put for downside protection.
    Bullish bias with limited upside and protected downside.
    Entry: bullish outlook.
    """

    name = "Bullish Long Seagull"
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

        if not is_bullish_trend(data, self.config.underlying):
            return []

        atm_call = get_atm_strike(chain, spot, "call")
        otm_call = get_otm_call(chain, spot, offset=self.config.call_offset)
        otm_put = get_otm_put(chain, spot, offset=self.config.put_offset)

        if atm_call is None or otm_call is None or otm_put is None:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, atm_call),
                SignalType.LONG,
                price_target=mid_price(atm_call),
            ),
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

        net_debit = mid_price(atm_call) + mid_price(otm_put) - mid_price(otm_call)

        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=0.6,
                metadata={
                    "strategy": "bullish_long_seagull",
                    "atm_call_strike": atm_call.strike,
                    "otm_call_strike": otm_call.strike,
                    "otm_put_strike": otm_put.strike,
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

"""Ratio spread and backspread strategies (2.36 - 2.39).

Call Ratio Backspread (2.36):
    Sell 1 lower-strike call, buy 2 higher-strike calls.
    Net long volatility on the upside; profits from a large rally.
    Limited downside risk.

Put Ratio Backspread (2.37):
    Sell 1 higher-strike put, buy 2 lower-strike puts.
    Net long volatility on the downside; profits from a large decline.
    Limited upside risk.

Ratio Call Spread (2.38):
    Buy 1 lower-strike call, sell 2 higher-strike calls.
    Opposite of 2.36.  Profits from a moderate rise but has unlimited
    risk above the upper strike.  Net short volatility.

Ratio Put Spread (2.39):
    Buy 1 higher-strike put, sell 2 lower-strike puts.
    Opposite of 2.37.  Profits from a moderate decline but has
    unlimited risk below the lower strike.  Net short volatility.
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
    is_high_iv_environment,
    is_low_iv_environment,
    make_leg,
    make_option_symbol,
    mid_price,
)


class CallRatioBackspread(Strategy):
    """Call Ratio Backspread (Section 2.36).

    Legs:
        1. Short 1 ATM/lower-strike call   (ratio=1)
        2. Long 2 higher-strike calls       (ratio=2)

    Entry: expect a large upside move; ideally entered for a net credit
    or small debit.  Low IV preferred for the long options.
    """

    name = "Call Ratio Backspread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        upper_offset: float = 0.05,
        long_ratio: float = 2.0,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            upper_offset=upper_offset,
            long_ratio=long_ratio,
            **params,
        )
        self.underlying = underlying
        self.upper_offset = upper_offset
        self.long_ratio = long_ratio

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        chain: OptionChain | None = kwargs.get("option_chain")
        if chain is None:
            return []
        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bullish_trend(data, self.underlying):
            return []

        lower_call = get_atm_strike(chain, spot, "call")
        upper_call = find_nearest_to_target(chain, spot * (1 + self.upper_offset), "call")
        if lower_call is None or upper_call is None:
            return []
        if lower_call.strike >= upper_call.strike:
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, lower_call), SignalType.SHORT, ratio=1.0, price_target=mid_price(lower_call)),
            make_leg(make_option_symbol(self.underlying, upper_call), SignalType.LONG, ratio=self.long_ratio, price_target=mid_price(upper_call)),
        ]

        net_cost = self.long_ratio * mid_price(upper_call) - mid_price(lower_call)

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.LONG,
            legs=legs,
            strength=0.6,
            metadata={
                "strategy": "call_ratio_backspread",
                "K1": lower_call.strike,
                "K2": upper_call.strike,
                "ratio": f"1:{self.long_ratio}",
                "net_cost": net_cost,
                "spot": spot,
            },
        )]

    def required_data(self) -> DataRequirements:
        return DataRequirements(symbols=[self.underlying], timeframe=Timeframe.DAILY, lookback_days=60, need_options_chain=True)


class PutRatioBackspread(Strategy):
    """Put Ratio Backspread (Section 2.37).

    Legs:
        1. Short 1 ATM/higher-strike put   (ratio=1)
        2. Long 2 lower-strike puts         (ratio=2)

    Entry: expect a large downside move; ideally entered for a net
    credit or small debit.
    """

    name = "Put Ratio Backspread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        lower_offset: float = 0.05,
        long_ratio: float = 2.0,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            lower_offset=lower_offset,
            long_ratio=long_ratio,
            **params,
        )
        self.underlying = underlying
        self.lower_offset = lower_offset
        self.long_ratio = long_ratio

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        chain: OptionChain | None = kwargs.get("option_chain")
        if chain is None:
            return []
        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bearish_trend(data, self.underlying):
            return []

        upper_put = get_atm_strike(chain, spot, "put")
        lower_put = find_nearest_to_target(chain, spot * (1 - self.lower_offset), "put")
        if upper_put is None or lower_put is None:
            return []
        if lower_put.strike >= upper_put.strike:
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, upper_put), SignalType.SHORT, ratio=1.0, price_target=mid_price(upper_put)),
            make_leg(make_option_symbol(self.underlying, lower_put), SignalType.LONG, ratio=self.long_ratio, price_target=mid_price(lower_put)),
        ]

        net_cost = self.long_ratio * mid_price(lower_put) - mid_price(upper_put)

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.SHORT,
            legs=legs,
            strength=0.6,
            metadata={
                "strategy": "put_ratio_backspread",
                "K1": lower_put.strike,
                "K2": upper_put.strike,
                "ratio": f"1:{self.long_ratio}",
                "net_cost": net_cost,
                "spot": spot,
            },
        )]

    def required_data(self) -> DataRequirements:
        return DataRequirements(symbols=[self.underlying], timeframe=Timeframe.DAILY, lookback_days=60, need_options_chain=True)


class RatioCallSpread(Strategy):
    """Ratio Call Spread (Section 2.38).

    Legs:
        1. Long 1 lower-strike call   (ratio=1)
        2. Short 2 higher-strike calls (ratio=2)

    Net short volatility.  Profits from moderate upside; unlimited risk
    above upper breakeven.
    Entry: mildly bullish, high IV (sell expensive options).
    """

    name = "Ratio Call Spread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        upper_offset: float = 0.05,
        short_ratio: float = 2.0,
        iv_threshold: float = 0.5,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            upper_offset=upper_offset,
            short_ratio=short_ratio,
            iv_threshold=iv_threshold,
            **params,
        )
        self.underlying = underlying
        self.upper_offset = upper_offset
        self.short_ratio = short_ratio
        self.iv_threshold = iv_threshold

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        chain: OptionChain | None = kwargs.get("option_chain")
        if chain is None:
            return []
        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bullish_trend(data, self.underlying):
            return []

        if not is_high_iv_environment(chain, data, self.underlying, threshold=self.iv_threshold):
            return []

        lower_call = get_atm_strike(chain, spot, "call")
        upper_call = find_nearest_to_target(chain, spot * (1 + self.upper_offset), "call")
        if lower_call is None or upper_call is None:
            return []
        if lower_call.strike >= upper_call.strike:
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, lower_call), SignalType.LONG, ratio=1.0, price_target=mid_price(lower_call)),
            make_leg(make_option_symbol(self.underlying, upper_call), SignalType.SHORT, ratio=self.short_ratio, price_target=mid_price(upper_call)),
        ]

        net_cost = mid_price(lower_call) - self.short_ratio * mid_price(upper_call)

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.LONG,
            legs=legs,
            strength=0.5,
            metadata={
                "strategy": "ratio_call_spread",
                "K1": lower_call.strike,
                "K2": upper_call.strike,
                "ratio": f"1:{self.short_ratio}",
                "net_cost": net_cost,
                "spot": spot,
            },
        )]

    def required_data(self) -> DataRequirements:
        return DataRequirements(symbols=[self.underlying], timeframe=Timeframe.DAILY, lookback_days=252, need_options_chain=True)


class RatioPutSpread(Strategy):
    """Ratio Put Spread (Section 2.39).

    Legs:
        1. Long 1 higher-strike put   (ratio=1)
        2. Short 2 lower-strike puts  (ratio=2)

    Net short volatility.  Profits from moderate downside; unlimited risk
    below lower breakeven.
    Entry: mildly bearish, high IV (sell expensive options).
    """

    name = "Ratio Put Spread"
    asset_classes = [AssetClass.OPTION]

    def __init__(
        self,
        underlying: str,
        lower_offset: float = 0.05,
        short_ratio: float = 2.0,
        iv_threshold: float = 0.5,
        **params: Any,
    ) -> None:
        super().__init__(
            underlying=underlying,
            lower_offset=lower_offset,
            short_ratio=short_ratio,
            iv_threshold=iv_threshold,
            **params,
        )
        self.underlying = underlying
        self.lower_offset = lower_offset
        self.short_ratio = short_ratio
        self.iv_threshold = iv_threshold

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        chain: OptionChain | None = kwargs.get("option_chain")
        if chain is None:
            return []
        spot = get_underlying_price(data, self.underlying)
        if spot is None:
            return []

        if not is_bearish_trend(data, self.underlying):
            return []

        if not is_high_iv_environment(chain, data, self.underlying, threshold=self.iv_threshold):
            return []

        upper_put = get_atm_strike(chain, spot, "put")
        lower_put = find_nearest_to_target(chain, spot * (1 - self.lower_offset), "put")
        if upper_put is None or lower_put is None:
            return []
        if lower_put.strike >= upper_put.strike:
            return []

        legs = [
            make_leg(make_option_symbol(self.underlying, upper_put), SignalType.LONG, ratio=1.0, price_target=mid_price(upper_put)),
            make_leg(make_option_symbol(self.underlying, lower_put), SignalType.SHORT, ratio=self.short_ratio, price_target=mid_price(lower_put)),
        ]

        net_cost = mid_price(upper_put) - self.short_ratio * mid_price(lower_put)

        return [build_signal(
            underlying=self.underlying,
            signal_type=SignalType.SHORT,
            legs=legs,
            strength=0.5,
            metadata={
                "strategy": "ratio_put_spread",
                "K1": lower_put.strike,
                "K2": upper_put.strike,
                "ratio": f"1:{self.short_ratio}",
                "net_cost": net_cost,
                "spot": spot,
            },
        )]

    def required_data(self) -> DataRequirements:
        return DataRequirements(symbols=[self.underlying], timeframe=Timeframe.DAILY, lookback_days=252, need_options_chain=True)

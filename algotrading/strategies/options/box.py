"""Box spread strategy (2.52).

Long Box (2.52):
    Combines a bull call spread and a bear put spread at the same
    strikes.  The payoff at expiration is always K2 - K1 regardless of
    the underlying price.  In efficient markets the cost should equal
    the present value of (K2 - K1); any deviation is an arbitrage
    opportunity.

    Legs:
        1. Long call at K1 + Short call at K2   (bull call spread)
        2. Long put at K2 + Short put at K1     (bear put spread)

    Used as an interest-rate arbitrage or to lock in a risk-free profit
    when options are mispriced.
"""

from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, OptionChain, Timeframe

from .helpers import (
    build_signal,
    find_nearest_to_target,
    get_underlying_price,
    make_leg,
    make_option_symbol,
    mid_price,
)


class LongBoxConfig(Config):
    underlying: str
    lower_offset: float = 0.03
    upper_offset: float = 0.03
    risk_free_rate: float = 0.05
    min_edge: float = 0.10


class LongBox(Strategy[LongBoxConfig]):
    """Long Box Spread (Section 2.52).

    Legs:
        1. Long call at K1    (ratio=1)
        2. Short call at K2   (ratio=1)
        3. Long put at K2     (ratio=1)
        4. Short put at K1    (ratio=1)

    K1 < K2.  Payoff at expiry = K2 - K1 (constant).

    Entry condition:
        The net cost of the box (sum of premiums) is less than the
        present value of K2 - K1.  The difference is a risk-free profit.

    Parameters:
        underlying: ticker of the underlying
        lower_offset: distance from spot to K1 (fraction, e.g. 0.03)
        upper_offset: distance from spot to K2 (fraction, e.g. 0.03)
        risk_free_rate: annualised risk-free rate for PV calculation
        min_edge: minimum mispricing (in $) to trigger the trade
    """

    name = "Long Box"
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

        k1_target = spot * (1 - self.config.lower_offset)
        k2_target = spot * (1 + self.config.upper_offset)

        k1_call = find_nearest_to_target(chain, k1_target, "call")
        k2_call = find_nearest_to_target(chain, k2_target, "call")
        k1_put = find_nearest_to_target(chain, k1_target, "put")
        k2_put = find_nearest_to_target(chain, k2_target, "put")

        if k1_call is None or k2_call is None or k1_put is None or k2_put is None:
            return []
        if k1_call.strike >= k2_call.strike:
            return []

        # Compute the net cost of the box
        # Bull call spread cost = C(K1) - C(K2)
        # Bear put spread cost  = P(K2) - P(K1)
        bull_call_cost = mid_price(k1_call) - mid_price(k2_call)
        bear_put_cost = mid_price(k2_put) - mid_price(k1_put)
        net_cost = bull_call_cost + bear_put_cost

        # Theoretical (PV of box payoff)
        # Approximate DTE from the call expiry
        dte_years = max((k1_call.expiry - chain.timestamp).days / 365.0, 1 / 365)
        box_payoff = k2_call.strike - k1_call.strike
        fair_value = box_payoff * np.exp(-self.config.risk_free_rate * dte_years)

        edge = fair_value - net_cost
        if edge < self.config.min_edge:
            return []

        legs = [
            make_leg(
                make_option_symbol(self.config.underlying, k1_call),
                SignalType.LONG,
                price_target=mid_price(k1_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2_call),
                SignalType.SHORT,
                price_target=mid_price(k2_call),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k2_put),
                SignalType.LONG,
                price_target=mid_price(k2_put),
            ),
            make_leg(
                make_option_symbol(self.config.underlying, k1_put),
                SignalType.SHORT,
                price_target=mid_price(k1_put),
            ),
        ]

        return [
            build_signal(
                underlying=self.config.underlying,
                signal_type=SignalType.LONG,
                legs=legs,
                strength=min(edge / box_payoff, 1.0),
                metadata={
                    "strategy": "long_box",
                    "K1": k1_call.strike,
                    "K2": k2_call.strike,
                    "net_cost": net_cost,
                    "fair_value": round(fair_value, 4),
                    "edge": round(edge, 4),
                    "box_payoff": box_payoff,
                    "spot": spot,
                },
            )
        ]

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.underlying],
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            need_options_chain=True,
        )

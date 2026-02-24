"""Roll yield strategy for commodities from '151 Trading Strategies'.

Implements:
- RollYieldStrategy (Section 9.1): Rank commodity futures by roll yield
  (difference between near and far futures prices, normalized). Go long
  commodities in backwardation (positive roll yield) and short commodities
  in contango (negative roll yield).

Roll yield is the return earned (or lost) from rolling a futures position
forward. In backwardation, the futures price converges up to spot, producing
a positive roll yield. In contango, the futures price converges down to spot,
producing a negative roll yield. This strategy captures the structural
tendency of commodity futures curves.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class RollYieldStrategyConfig(Config):
    symbols: list[str]
    pairs: Any = None
    long_pct: float = 0.8
    short_pct: float = 0.2
    annualize: bool = False
    days_between: int = 60
    lookback: int = 5


class RollYieldStrategy(Strategy[RollYieldStrategyConfig]):
    """Roll yield strategy (Section 9.1).

    For each commodity, the strategy computes:

        roll_yield = (near_price - far_price) / far_price

    or, equivalently, the annualized roll yield if days-to-expiry are known:

        annualized_roll_yield = roll_yield * (365 / days_between_contracts)

    Commodities are ranked cross-sectionally by roll yield. The strategy
    goes long the top quintile (highest roll yield = deepest backwardation)
    and short the bottom quintile (most negative roll yield = steepest contango).

    The data format expects each symbol to represent a single futures contract.
    For each commodity, two symbols must be provided (near and far month) as
    consecutive pairs in the symbols list, or via the ``pairs`` parameter.

    Parameters
    ----------
    symbols : list[str]
        Alternating near/far month symbols: [near1, far1, near2, far2, ...].
    pairs : list[tuple[str, str]] | None
        Explicit (near, far) pairs. If provided, overrides alternating symbols.
    long_pct : float
        Top percentile threshold for long (default 0.8, i.e. top quintile).
    short_pct : float
        Bottom percentile threshold for short (default 0.2).
    annualize : bool
        If True, annualize roll yield using days_between param (default False).
    days_between : int
        Average days between contract expirations for annualization (default 60).
    lookback : int
        Rolling window to smooth roll yield (default 5, set to 1 for no smoothing).
    """

    name: str = "Roll Yield (9.1)"
    asset_classes: list[AssetClass] = [AssetClass.COMMODITY]

    def _get_pairs(self) -> list[tuple[str, str]]:
        """Return list of (near, far) pairs."""
        if self.config.pairs is not None:
            return self.config.pairs
        # Default: treat symbols as alternating near/far
        pairs = []
        for i in range(0, len(self.config.symbols) - 1, 2):
            pairs.append((self.config.symbols[i], self.config.symbols[i + 1]))
        return pairs

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        pairs = self._get_pairs()
        if not pairs:
            return signals

        # Compute roll yield for each commodity pair
        roll_yields: dict[str, float] = {}
        pair_map: dict[str, tuple[str, str]] = {}

        for near_sym, far_sym in pairs:
            near_df = data.get(near_sym)
            far_df = data.get(far_sym)

            if near_df is None or far_df is None:
                continue
            if (
                len(near_df) < self.config.lookback
                or len(far_df) < self.config.lookback
            ):
                continue

            near_close = near_df["Close"]
            far_close = far_df["Close"]

            # Align
            aligned = pd.concat(
                [near_close, far_close], axis=1, keys=["near", "far"]
            ).dropna()

            if len(aligned) < self.config.lookback:
                continue

            # Roll yield: (near - far) / far
            ry = (aligned["near"] - aligned["far"]) / aligned["far"]

            # Smooth with rolling mean
            if self.config.lookback > 1:
                ry_smooth = ry.rolling(self.config.lookback).mean()
            else:
                ry_smooth = ry

            current_ry = ry_smooth.iloc[-1]
            if np.isnan(current_ry):
                continue

            if self.config.annualize:
                current_ry = current_ry * (365.0 / self.config.days_between)

            # Use the near-month symbol as the identifier for the commodity
            commodity_id = near_sym
            roll_yields[commodity_id] = float(current_ry)
            pair_map[commodity_id] = (near_sym, far_sym)

        if len(roll_yields) < 2:
            return signals

        # Cross-sectional ranking
        scores = pd.Series(roll_yields)
        ranks = scores.rank(pct=True)

        n_long = max(1, int((ranks >= self.config.long_pct).sum()))
        n_short = max(1, int((ranks <= self.config.short_pct).sum()))

        for commodity_id, pct_rank in ranks.items():
            commodity_id = str(commodity_id)
            near_sym, far_sym = pair_map[commodity_id]
            ry = roll_yields[commodity_id]

            if pct_rank >= self.config.long_pct:
                # Backwardation: positive roll yield -> go LONG
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                weight = 1.0 / n_long

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=near_sym,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "roll_yield": ry,
                            "percentile_rank": float(pct_rank),
                            "term_structure": "backwardation" if ry > 0 else "contango",
                            "far_contract": far_sym,
                            "strategy_section": "9.1",
                        },
                    )
                )

            elif pct_rank <= self.config.short_pct:
                # Contango: negative roll yield -> go SHORT
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                weight = -1.0 / n_short

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=near_sym,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "roll_yield": ry,
                            "percentile_rank": float(pct_rank),
                            "term_structure": "backwardation" if ry > 0 else "contango",
                            "far_contract": far_sym,
                            "strategy_section": "9.1",
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.lookback + 30,
        )

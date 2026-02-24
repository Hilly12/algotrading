"""FX Momentum and Carry Combination strategy (Section 8.4).

Combines momentum signals (based on past returns over a formation window) with
carry signals (based on interest rate differentials) using configurable weights.
The combined score is used to rank currencies cross-sectionally, going long the
top portfolio and short the bottom.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class FXMomentumCarryStrategyConfig(Config):
    symbols: list[str]
    formation_period: int = 60
    momentum_weight: float = 0.5
    carry_weight: float = 0.5
    long_pct: float = 0.8
    short_pct: float = 0.2
    base_rate: float = 0.05


class FXMomentumCarryStrategy(Strategy[FXMomentumCarryStrategyConfig]):
    """FX Momentum & Carry Combo (Section 8.4).

    For each currency pair:
    1. Compute a *momentum score* = cumulative return over the formation period.
    2. Compute a *carry score* = interest rate of the foreign currency minus
       domestic rate (from kwargs["interest_rates"]).
    3. Rank both scores cross-sectionally, convert to percentile ranks.
    4. Combined score = w_mom * momentum_rank + w_carry * carry_rank.
    5. Long the top quintile of combined scores, short the bottom quintile.

    Parameters
    ----------
    symbols : list[str]
        FX pair symbols.
    formation_period : int
        Lookback in trading days for momentum return (default 60).
    momentum_weight : float
        Weight of momentum signal (default 0.5).
    carry_weight : float
        Weight of carry signal (default 0.5).
    long_pct : float
        Top percentile for longs (default 0.8).
    short_pct : float
        Bottom percentile for shorts (default 0.2).
    base_rate : float
        Domestic (USD) interest rate (default 0.05).
    """

    name: str = "FX Momentum & Carry Combo (8.4)"
    asset_classes: list[AssetClass] = [AssetClass.FOREX]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        interest_rates: dict[str, float] | None = kwargs.get("interest_rates")

        # -- Momentum scores --
        momentum_scores: dict[str, float] = {}
        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.formation_period + 1:
                continue
            close = df["Close"]
            ret = close.iloc[-1] / close.iloc[-self.config.formation_period] - 1.0
            momentum_scores[symbol] = float(ret)

        # -- Carry scores --
        carry_scores: dict[str, float] = {}
        if interest_rates:
            for symbol in self.config.symbols:
                if symbol in interest_rates:
                    carry_scores[symbol] = (
                        interest_rates[symbol] - self.config.base_rate
                    )

        # Determine common universe
        if carry_scores:
            common = set(momentum_scores.keys()) & set(carry_scores.keys())
        else:
            # If no carry data, use pure momentum
            common = set(momentum_scores.keys())

        if len(common) < 3:
            return signals

        common_symbols = sorted(common)

        # Rank momentum
        mom_series = pd.Series({s: momentum_scores[s] for s in common_symbols})
        mom_ranks = mom_series.rank(pct=True)

        # Rank carry (if available)
        if carry_scores:
            carry_series = pd.Series({s: carry_scores[s] for s in common_symbols})
            carry_ranks = carry_series.rank(pct=True)
        else:
            carry_ranks = pd.Series(0.5, index=mom_ranks.index)

        # Combined score
        total_weight = self.config.momentum_weight + self.config.carry_weight
        combined = (
            self.config.momentum_weight * mom_ranks
            + self.config.carry_weight * carry_ranks
        ) / total_weight
        combined_ranks = combined.rank(pct=True)

        n_long = int((combined_ranks >= self.config.long_pct).sum())
        n_short = int((combined_ranks <= self.config.short_pct).sum())

        for symbol in common_symbols:
            pct_rank = combined_ranks[symbol]
            if pct_rank >= self.config.long_pct:
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                weight = 1.0 / max(n_long, 1)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "momentum_return": float(mom_series[symbol]),
                            "momentum_rank": float(mom_ranks[symbol]),
                            "carry_rank": float(carry_ranks[symbol]),
                            "combined_rank": float(pct_rank),
                        },
                    )
                )
            elif pct_rank <= self.config.short_pct:
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                weight = -1.0 / max(n_short, 1)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "momentum_return": float(mom_series[symbol]),
                            "momentum_rank": float(mom_ranks[symbol]),
                            "carry_rank": float(carry_ranks[symbol]),
                            "combined_rank": float(pct_rank),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.formation_period + 10,
            extra={"interest_rates": True},
        )

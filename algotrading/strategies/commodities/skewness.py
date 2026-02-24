"""Skewness premium strategy for commodities from '151 Trading Strategies'.

Implements:
- SkewnessPremiumStrategy (Section 9.5): Rank commodities by their historical
  return skewness. Short positive-skew commodities (lottery-like payoffs that
  are over-priced due to demand) and long negative-skew commodities (insurance-
  like payoffs that are under-priced due to avoidance).

The skewness premium arises because investors exhibit a preference for
positive-skew assets (like lottery tickets), driving their prices above
fair value and reducing expected returns. Conversely, negative-skew assets
(which can produce large losses) are avoided, making them relatively cheap
with higher expected returns. This strategy harvests the skewness risk premium.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class SkewnessPremiumStrategyConfig(Config):
    symbols: list[str]
    lookback: int = 126
    long_pct: float = 0.2
    short_pct: float = 0.8
    use_robust: bool = False
    min_observations: int = 60
    smoothing: int = 5


class SkewnessPremiumStrategy(Strategy[SkewnessPremiumStrategyConfig]):
    """Skewness premium strategy (Section 9.5).

    For each commodity, computes the skewness of returns over a lookback period:

        skew = E[(r - mu)^3] / sigma^3

    Cross-sectional ranking:
    - Short the top quintile (most positive skew = lottery-like, overpriced).
    - Long the bottom quintile (most negative skew = underpriced due to avoidance).

    The strategy can use either the standard sample skewness or a more robust
    measure (quantile-based skewness) to reduce sensitivity to outliers.

    Parameters
    ----------
    symbols : list[str]
        Commodity futures symbols.
    lookback : int
        Rolling window in trading days for skewness computation (default 126 = ~6 months).
    long_pct : float
        Bottom percentile for going long (default 0.2 = most negative skew).
    short_pct : float
        Top percentile for going short (default 0.8 = most positive skew).
    use_robust : bool
        If True, use quantile-based skewness measure (default False).
    min_observations : int
        Minimum number of return observations required (default 60).
    smoothing : int
        Rolling window for smoothing the skewness estimate (default 5).
    """

    name: str = "Skewness Premium (9.5)"
    asset_classes: list[AssetClass] = [AssetClass.COMMODITY]

    def _compute_skewness(self, returns: pd.Series) -> float | None:
        """Compute skewness of a return series."""
        clean = returns.dropna()
        if len(clean) < self.config.min_observations:
            return None

        if self.config.use_robust:
            # Quantile-based (Bowley) skewness: robust to outliers
            q25 = clean.quantile(0.25)
            q50 = clean.quantile(0.50)
            q75 = clean.quantile(0.75)
            iqr = q75 - q25
            if iqr == 0:
                return 0.0
            bowley_skew = (q75 + q25 - 2 * q50) / iqr
            return float(bowley_skew)
        else:
            # Standard sample skewness (Fisher's definition)
            skew = stats.skew(clean.values, bias=False)
            return float(skew) if not np.isnan(skew) else None

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        skew_scores: dict[str, float] = {}
        skew_details: dict[str, dict] = {}

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.lookback + 5:
                continue

            close = df["Close"]
            returns = close.pct_change().dropna()

            if len(returns) < self.config.lookback:
                continue

            # Compute rolling skewness over the lookback window
            window_returns = returns.iloc[-self.config.lookback :]
            skew = self._compute_skewness(window_returns)

            if skew is None:
                continue

            # Optional smoothing: compute multiple rolling estimates and average
            if (
                self.config.smoothing > 1
                and len(returns) >= self.config.lookback + self.config.smoothing
            ):
                rolling_skews = []
                for i in range(self.config.smoothing):
                    offset = i
                    end = len(returns) - offset
                    start = end - self.config.lookback
                    if start < 0:
                        break
                    s = self._compute_skewness(returns.iloc[start:end])
                    if s is not None:
                        rolling_skews.append(s)
                if rolling_skews:
                    skew = float(np.mean(rolling_skews))

            skew_scores[symbol] = skew

            # Additional statistics for metadata
            kurtosis = float(stats.kurtosis(window_returns.values, bias=False))
            mean_ret = float(window_returns.mean())
            std_ret = float(window_returns.std())

            skew_details[symbol] = {
                "skewness": skew,
                "kurtosis": kurtosis,
                "mean_return": mean_ret,
                "std_return": std_ret,
                "num_observations": len(window_returns),
            }

        if len(skew_scores) < 2:
            return signals

        # Cross-sectional ranking by skewness
        scores = pd.Series(skew_scores)
        ranks = scores.rank(pct=True)

        # Note: we LONG negative-skew (low rank) and SHORT positive-skew (high rank)
        n_long = max(1, int((ranks <= self.config.long_pct).sum()))
        n_short = max(1, int((ranks >= self.config.short_pct).sum()))

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            details = skew_details[symbol]
            skew = skew_scores[symbol]

            if pct_rank <= self.config.long_pct:
                # Most negative skew: LONG (harvest negative skewness premium)
                strength = float(
                    (self.config.long_pct - pct_rank) / self.config.long_pct
                )
                weight = 1.0 / n_long

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            **details,
                            "percentile_rank": float(pct_rank),
                            "signal": "negative_skew_long",
                            "strategy_section": "9.5",
                        },
                    )
                )

            elif pct_rank >= self.config.short_pct:
                # Most positive skew: SHORT (positive-skew assets are overpriced)
                strength = float(
                    (pct_rank - self.config.short_pct) / (1.0 - self.config.short_pct)
                )
                weight = -1.0 / n_short

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            **details,
                            "percentile_rank": float(pct_rank),
                            "signal": "positive_skew_short",
                            "strategy_section": "9.5",
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.lookback + self.config.smoothing + 30,
        )

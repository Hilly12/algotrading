"""Commodity value strategy from '151 Trading Strategies'.

Implements:
- CommodityValueStrategy (Section 9.4): Compare current commodity price to its
  5-year (or configurable) historical average. Long commodities trading well below
  their long-term average (cheap / undervalued), short those trading well above
  (expensive / overvalued).

This is a classic value/mean-reversion strategy applied to commodity futures.
The key insight is that commodity prices are anchored by production costs and
tend to mean-revert over multi-year horizons. Extreme deviations from the
long-term average present opportunities as supply/demand eventually rebalance.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class CommodityValueStrategyConfig(Config):
    symbols: list[str]
    lookback_years: float = 5.0
    long_pct: float = 0.8
    short_pct: float = 0.2
    use_log_prices: bool = True
    smoothing: int = 21
    min_history: int = 504


class CommodityValueStrategy(Strategy[CommodityValueStrategyConfig]):
    """Commodity value strategy (Section 9.4).

    For each commodity, computes:

        value_score = (long_term_average - current_price) / long_term_std

    This is effectively a negative z-score: a high value_score means the
    commodity is trading well below its historical average (cheap).

    Cross-sectional ranking:
    - Long the top quintile (most undervalued / cheapest relative to history).
    - Short the bottom quintile (most overvalued / most expensive).

    Parameters
    ----------
    symbols : list[str]
        Commodity futures symbols.
    lookback_years : float
        Number of years for long-term average calculation (default 5.0).
    long_pct : float
        Top percentile for going long (default 0.8, i.e. top quintile).
    short_pct : float
        Bottom percentile for going short (default 0.2).
    use_log_prices : bool
        If True, compute z-score on log prices for better normalization
        across commodities with different price levels (default True).
    smoothing : int
        Rolling window to smooth the value signal (default 21).
    min_history : int
        Minimum trading days of history required (default 504 = ~2 years).
    """

    name: str = "Commodity Value (9.4)"
    asset_classes: list[AssetClass] = [AssetClass.COMMODITY]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        lookback_days = int(self.config.lookback_years * 252)
        value_scores: dict[str, float] = {}
        price_info: dict[str, dict] = {}

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.min_history:
                continue

            close = df["Close"]

            if self.config.use_log_prices:
                prices = np.log(close)
            else:
                prices = close

            # Use the available history up to lookback_days
            window = min(lookback_days, len(prices))
            price_window = prices.iloc[-window:]

            # Long-term mean and standard deviation
            lt_mean = price_window.mean()
            lt_std = price_window.std()

            if lt_std == 0 or np.isnan(lt_std) or np.isnan(lt_mean):
                continue

            # Value score: positive = cheap, negative = expensive
            current = prices.iloc[-1]
            value_z = (lt_mean - current) / lt_std

            # Optional smoothing: compute rolling value z-score and use the
            # smoothed version to reduce noise
            if self.config.smoothing > 1 and len(prices) >= window:
                rolling_mean = prices.rolling(window).mean()
                rolling_std = prices.rolling(window).std()
                rolling_value = (rolling_mean - prices) / rolling_std
                rolling_value = rolling_value.replace([np.inf, -np.inf], np.nan)
                smoothed = rolling_value.rolling(self.config.smoothing).mean()
                final_value = smoothed.iloc[-1]
                if np.isnan(final_value):
                    final_value = value_z
            else:
                final_value = value_z

            value_scores[symbol] = float(final_value)

            # Store metadata
            if self.config.use_log_prices:
                current_real = close.iloc[-1]
                mean_real = np.exp(lt_mean)
            else:
                current_real = close.iloc[-1]
                mean_real = lt_mean

            price_info[symbol] = {
                "current_price": float(current_real),
                "long_term_mean": float(mean_real),
                "value_zscore": float(final_value),
                "pct_from_mean": float((current_real / mean_real - 1.0) * 100),
            }

        if len(value_scores) < 2:
            return signals

        # Cross-sectional ranking
        scores = pd.Series(value_scores)
        ranks = scores.rank(pct=True)

        n_long = max(1, int((ranks >= self.config.long_pct).sum()))
        n_short = max(1, int((ranks <= self.config.short_pct).sum()))

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            info = price_info[symbol]

            if pct_rank >= self.config.long_pct:
                # Most undervalued: go LONG
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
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
                            **info,
                            "percentile_rank": float(pct_rank),
                            "signal": "undervalued",
                            "strategy_section": "9.4",
                        },
                    )
                )

            elif pct_rank <= self.config.short_pct:
                # Most overvalued: go SHORT
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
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
                            **info,
                            "percentile_rank": float(pct_rank),
                            "signal": "overvalued",
                            "strategy_section": "9.4",
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=int(self.config.lookback_years * 252) + 30,
        )

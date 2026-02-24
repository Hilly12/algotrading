"""Fundamental Macro Momentum strategy (Section 19.2).

Trade global macro assets (bonds, currencies, commodities, equities) based on
momentum in macroeconomic indicators.  When macro indicators (GDP growth,
PMI, trade balance, etc.) are improving, go long risk assets; when
deteriorating, reduce exposure or go short.

The strategy ranks countries/assets by the rate of change in their macro
indicators and positions accordingly.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.market_data import MacroIndicators
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class MacroMomentumStrategyConfig(Config):
    symbols: list[str]
    indicator_weights: dict[str, float] = {
        "gdp_growth": 0.25,
        "pmi": 0.25,
        "unemployment": 0.15,
        "trade_balance": 0.15,
        "industrial_production": 0.20,
    }
    formation_period: int = 6
    long_pct: float = 0.8
    short_pct: float = 0.2


class MacroMomentumStrategy(Strategy[MacroMomentumStrategyConfig]):
    """Fundamental Macro Momentum (Section 19.2).

    For each asset/country, compute a composite macro momentum score from
    the rate of change in economic indicators over a formation period.

    Macro indicators (passed via kwargs["macro_data"]):
    - GDP growth rate (quarter-over-quarter or year-over-year).
    - PMI (Purchasing Managers Index) level and change.
    - Unemployment rate change (inverted: declining = good).
    - Trade balance change.
    - Industrial production growth.

    Scores are ranked cross-sectionally.  Long top quintile, short bottom.

    Parameters
    ----------
    symbols : list[str]
        Asset symbols (ETFs, futures, or indices representing countries/markets).
    indicator_weights : dict[str, float]
        Weights for each macro indicator.
    formation_period : int
        Months of macro data to consider for momentum (default 6).
    long_pct / short_pct : float
        Percentile thresholds.
    """

    name: str = "Macro Momentum (19.2)"
    asset_classes: list[AssetClass] = [
        AssetClass.BOND,
        AssetClass.FOREX,
        AssetClass.COMMODITY,
        AssetClass.ETF,
    ]

    def _compute_macro_score(self, indicators: MacroIndicators) -> float | None:
        """Compute composite macro momentum score for a single asset/country."""
        weights = self.config.indicator_weights
        score = 0.0
        total_weight = 0.0

        for indicator, weight in weights.items():
            value = getattr(indicators, indicator, None)
            if value is None:
                continue

            if isinstance(value, (list, pd.Series)):
                # Time series: compute momentum (change over formation period)
                series = pd.Series(value) if isinstance(value, list) else value
                if len(series) >= 2:
                    momentum = float(series.iloc[-1] - series.iloc[0])
                else:
                    continue
            else:
                momentum = float(value)

            # Invert unemployment (decreasing = positive signal)
            if indicator == "unemployment":
                momentum = -momentum

            score += weight * momentum
            total_weight += weight

        if total_weight == 0:
            return None

        return score / total_weight

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        macro_data: dict[str, MacroIndicators] | None = kwargs.get("macro_data")
        if not macro_data:
            # Fallback: use price momentum as proxy for macro momentum
            scores: dict[str, float] = {}
            for symbol in self.config.symbols:
                df = data.get(symbol)
                if df is None or len(df) < 126:  # ~6 months
                    continue
                ret = df["Close"].iloc[-1] / df["Close"].iloc[-126] - 1.0
                scores[symbol] = float(ret)

            if len(scores) < 3:
                return signals

            macro_data_proxy = True
        else:
            scores = {}
            for symbol in self.config.symbols:
                indicators = macro_data.get(symbol, MacroIndicators())
                s = self._compute_macro_score(indicators)
                if s is not None:
                    scores[symbol] = s
            macro_data_proxy = False

        if len(scores) < 3:
            return signals

        score_series = pd.Series(scores)
        ranks = score_series.rank(pct=True)

        n_long = int((ranks >= self.config.long_pct).sum())
        n_short = int((ranks <= self.config.short_pct).sum())

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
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
                            "strategy": "macro_momentum",
                            "macro_score": float(score_series[symbol]),
                            "percentile_rank": float(pct_rank),
                            "price_proxy": macro_data_proxy,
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
                            "strategy": "macro_momentum",
                            "macro_score": float(score_series[symbol]),
                            "percentile_rank": float(pct_rank),
                            "price_proxy": macro_data_proxy,
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=252,
            extra={"macro_data": True},
        )

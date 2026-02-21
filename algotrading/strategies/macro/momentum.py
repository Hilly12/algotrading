"""Fundamental Macro Momentum strategy (Section 19.2).

Trade global macro assets (bonds, currencies, commodities, equities) based on
momentum in macroeconomic indicators.  When macro indicators (GDP growth,
PMI, trade balance, etc.) are improving, go long risk assets; when
deteriorating, reduce exposure or go short.

The strategy ranks countries/assets by the rate of change in their macro
indicators and positions accordingly.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class MacroMomentumStrategy(Strategy):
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
        AssetClass.BOND, AssetClass.FOREX, AssetClass.COMMODITY, AssetClass.ETF,
    ]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "indicator_weights": {
                "gdp_growth": 0.25,
                "pmi": 0.25,
                "unemployment": 0.15,
                "trade_balance": 0.15,
                "industrial_production": 0.20,
            },
            "formation_period": 6,
            "long_pct": 0.8,
            "short_pct": 0.2,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def _compute_macro_score(self, indicators: dict[str, Any]) -> float | None:
        """Compute composite macro momentum score for a single asset/country."""
        weights = self.indicator_weights
        score = 0.0
        total_weight = 0.0

        for indicator, weight in weights.items():
            value = indicators.get(indicator)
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

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        macro_data: dict[str, dict] | None = kwargs.get("macro_data")
        if not macro_data:
            # Fallback: use price momentum as proxy for macro momentum
            scores: dict[str, float] = {}
            for symbol in self.symbols:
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
            for symbol in self.symbols:
                indicators = macro_data.get(symbol, {})
                s = self._compute_macro_score(indicators)
                if s is not None:
                    scores[symbol] = s
            macro_data_proxy = False

        if len(scores) < 3:
            return signals

        score_series = pd.Series(scores)
        ranks = score_series.rank(pct=True)

        n_long = int((ranks >= self.long_pct).sum())
        n_short = int((ranks <= self.short_pct).sum())

        for symbol, pct_rank in ranks.items():
            if pct_rank >= self.long_pct:
                strength = float((pct_rank - self.long_pct) / (1.0 - self.long_pct))
                weight = 1.0 / max(n_long, 1)
                signals.append(Signal(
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
                ))
            elif pct_rank <= self.short_pct:
                strength = float((self.short_pct - pct_rank) / self.short_pct)
                weight = -1.0 / max(n_short, 1)
                signals.append(Signal(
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
                ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=252,
            extra={"macro_data": True},
        )

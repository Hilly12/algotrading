"""Value strategy from '151 Trading Strategies'.

Implements:
- ValueStrategy (Section 3.3): Rank stocks by book-to-market ratio (or other
  value metrics), long the top quintile (deep value), short the bottom quintile
  (growth / glamour).
"""

from datetime import datetime
from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.market_data import FundamentalData
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class ValueStrategyConfig(Config):
    symbols: list[str]
    value_metric: str = "book_to_market"
    long_pct: float = 0.9
    short_pct: float = 0.1
    composite_weights: dict[str, float] = {
        "book_to_market": 0.3,
        "earnings_yield": 0.3,
        "cash_flow_yield": 0.2,
        "dividend_yield": 0.1,
        "sales_to_price": 0.1,
    }


class ValueStrategy(Strategy[ValueStrategyConfig]):
    """Cross-sectional value strategy (Section 3.3).

    The canonical value signal is the book-to-market (B/M) ratio.  Stocks with
    high B/M are classified as *value* stocks and those with low B/M as
    *growth*.  The strategy goes long the top decile and short the bottom
    decile of the cross-section, rebalanced at a fixed frequency.

    Fundamental data is passed via *kwargs*:
        kwargs["fundamentals"] : dict[str, dict] mapping symbol -> dict with
            keys "book_value", "market_cap" (and optionally "earnings",
            "cash_flow", "sales", "dividends" for composite scoring).

    If no fundamental data is supplied, the strategy uses a *price-based
    proxy*: trailing earnings yield estimated as inverse of trailing P/E
    computed from operating-cash-flow-like rolling metric (very rough).

    Parameters
    ----------
    symbols : list[str]
        Universe of stock tickers.
    value_metric : str
        Which value ratio to rank on.  One of "book_to_market", "earnings_yield",
        "cash_flow_yield", "dividend_yield", "sales_to_price", "composite"
        (default "book_to_market").
    long_pct / short_pct : float
        Top / bottom percentile thresholds (default 0.9 / 0.1).
    composite_weights : dict[str, float] | None
        Weights for composite metric (only used when value_metric="composite").
    """

    name: str = "Value (3.3)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_single_metric(
        fundamentals: dict[str, FundamentalData],
        metric: str,
        symbols: list[str],
    ) -> dict[str, float]:
        """Compute a single value metric for each symbol."""
        scores: dict[str, float] = {}
        for sym in symbols:
            if sym not in fundamentals:
                continue
            fdata = fundamentals[sym]
            bv = fdata.book_value
            mcap = fdata.market_cap
            earnings = fdata.earnings
            cash_flow = fdata.cash_flow
            dividends = fdata.dividends
            sales = fdata.sales

            if mcap <= 0:
                continue

            if metric == "book_to_market":
                scores[sym] = bv / mcap if bv else 0.0
            elif metric == "earnings_yield":
                scores[sym] = earnings / mcap if earnings else 0.0
            elif metric == "cash_flow_yield":
                scores[sym] = cash_flow / mcap if cash_flow else 0.0
            elif metric == "dividend_yield":
                scores[sym] = dividends / mcap if dividends else 0.0
            elif metric == "sales_to_price":
                scores[sym] = sales / mcap if sales else 0.0
            else:
                scores[sym] = bv / mcap if bv else 0.0
        return scores

    # ------------------------------------------------------------------
    # main logic
    # ------------------------------------------------------------------

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        fundamentals: dict[str, FundamentalData] | None = kwargs.get("fundamentals")

        # ---- compute value scores ----
        value_scores: dict[str, float] = {}

        if fundamentals:
            if self.config.value_metric == "composite":
                # Combine multiple value metrics
                metric_ranks: dict[str, pd.Series] = {}
                for metric, weight in self.config.composite_weights.items():
                    raw = self._compute_single_metric(
                        fundamentals, metric, self.config.symbols
                    )
                    if raw:
                        s = pd.Series(raw)
                        metric_ranks[metric] = s.rank(pct=True) * weight
                if metric_ranks:
                    combined = pd.DataFrame(metric_ranks).sum(axis=1)
                    value_scores = combined.to_dict()
            else:
                value_scores = self._compute_single_metric(
                    fundamentals, self.config.value_metric, self.config.symbols
                )
        else:
            # Price-based proxy: inverse trailing P/E estimated from price
            # momentum reversal (cheap stocks have low recent returns).
            # A very rough heuristic: 1-year return inversion.
            for symbol in self.config.symbols:
                df = data.get(symbol)
                if df is None or len(df) < 252:
                    continue
                close = df["Close"]
                trailing_ret = close.iloc[-1] / close.iloc[-252] - 1.0
                # Value proxy: stocks with *lower* trailing returns are cheaper.
                value_scores[symbol] = -trailing_ret

        if len(value_scores) < 2:
            return signals

        scores = pd.Series(value_scores)
        ranks = scores.rank(pct=True)

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            if pct_rank >= self.config.long_pct:
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                weight = 1.0 / max(1, int((ranks >= self.config.long_pct).sum()))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "value_score": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                            "metric": self.config.value_metric,
                        },
                    )
                )
            elif pct_rank <= self.config.short_pct:
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                weight = -1.0 / max(1, int((ranks <= self.config.short_pct).sum()))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "value_score": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                            "metric": self.config.value_metric,
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=252,
            need_fundamentals=True,
        )

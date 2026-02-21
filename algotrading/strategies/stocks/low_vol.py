"""Low-volatility and multi-factor strategies from '151 Trading Strategies'.

Implements:
- LowVolatilityStrategy (Section 3.4): Long low-vol quintile, short high-vol
  quintile (the low-volatility anomaly).
- ImpliedVolStrategy (Section 3.5): Long stocks with low IV/HV ratio, short
  stocks with high IV/HV ratio.
- MultifactorPortfolioStrategy (Section 3.6): Combine momentum, value, and
  quality factors with configurable weights to construct a portfolio.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.strategy import Strategy, DataRequirements
from algotrading.core.signal import Signal, SignalType
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.volatility import historical_volatility, realized_volatility


# ---------------------------------------------------------------------------
# Section 3.4 -- Low-Volatility Anomaly
# ---------------------------------------------------------------------------

class LowVolatilityStrategy(Strategy):
    """Low-volatility anomaly strategy (Section 3.4).

    Historically, low-volatility stocks have earned higher risk-adjusted
    returns than high-volatility stocks, contradicting the CAPM.

    Rank stocks by their trailing realised volatility.  Go long the
    lowest-volatility quintile and short the highest-volatility quintile.

    Parameters
    ----------
    symbols : list[str]
    vol_window : int
        Lookback in trading days for volatility estimation (default 60).
    long_pct : float
        Bottom percentile threshold for long (default 0.2, i.e. bottom quintile).
    short_pct : float
        Top percentile threshold for short (default 0.8).
    vol_type : str
        "historical" or "realized" (default "historical").
    """

    name: str = "Low Volatility Anomaly (3.4)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "vol_window": 60,
            "long_pct": 0.2,
            "short_pct": 0.8,
            "vol_type": "historical",
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        vol_scores: dict[str, float] = {}

        for symbol in self.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.vol_window + 10:
                continue
            close = df["Close"]
            if self.vol_type == "realized":
                vol = realized_volatility(close, self.vol_window)
            else:
                vol = historical_volatility(close, self.vol_window)

            if vol.dropna().empty:
                continue
            vol_scores[symbol] = float(vol.iloc[-1])

        if len(vol_scores) < 5:
            return signals

        scores = pd.Series(vol_scores)
        ranks = scores.rank(pct=True)

        # Low vol => long (bottom quintile by rank, i.e. rank <= long_pct)
        n_long = max(1, int((ranks <= self.long_pct).sum()))
        n_short = max(1, int((ranks >= self.short_pct).sum()))

        for symbol, pct_rank in ranks.items():
            if pct_rank <= self.long_pct:
                # Low vol => long
                strength = float(1.0 - pct_rank / self.long_pct)
                weight = 1.0 / n_long
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=min(strength, 1.0),
                    target_weight=weight,
                    metadata={"volatility": float(scores[symbol]),
                              "vol_rank": float(pct_rank)},
                ))
            elif pct_rank >= self.short_pct:
                # High vol => short
                strength = float((pct_rank - self.short_pct) / (1.0 - self.short_pct))
                weight = -1.0 / n_short
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.SHORT,
                    strength=min(strength, 1.0),
                    target_weight=weight,
                    metadata={"volatility": float(scores[symbol]),
                              "vol_rank": float(pct_rank)},
                ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.vol_window + 30,
        )


# ---------------------------------------------------------------------------
# Section 3.5 -- Implied Volatility Strategy
# ---------------------------------------------------------------------------

class ImpliedVolStrategy(Strategy):
    """Implied vs. historical volatility strategy (Section 3.5).

    Stocks where implied volatility (IV) is low relative to historical
    volatility (HV) tend to have options that are cheap.  Conversely, high
    IV/HV means options are expensive (and the stock itself may be overbought
    by hedgers).

    The strategy ranks stocks by the IV/HV ratio.  Long the bottom quintile
    (cheap IV), short the top quintile (expensive IV).

    Implied-vol data is passed via kwargs:
        kwargs["implied_vols"] : dict[str, float] mapping symbol -> IV

    Parameters
    ----------
    symbols : list[str]
    hv_window : int
        Historical-vol lookback (default 30).
    long_pct : float
        Bottom percentile (low IV/HV) for long (default 0.2).
    short_pct : float
        Top percentile (high IV/HV) for short (default 0.8).
    """

    name: str = "Implied Vol (3.5)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "hv_window": 30,
            "long_pct": 0.2,
            "short_pct": 0.8,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        implied_vols: dict[str, float] | None = kwargs.get("implied_vols")
        if implied_vols is None:
            # Without IV data we cannot compute the ratio -- try to extract
            # from options chain if available.
            option_chains = kwargs.get("option_chains", {})
            implied_vols = {}
            for sym, chain in option_chains.items():
                # Average IV of near-the-money options
                ivs = [q.implied_vol for q in chain.quotes if q.implied_vol and q.implied_vol > 0]
                if ivs:
                    implied_vols[sym] = float(np.mean(ivs))

        if not implied_vols:
            return signals

        iv_hv_ratios: dict[str, float] = {}

        for symbol in self.symbols:
            if symbol not in implied_vols:
                continue
            df = data.get(symbol)
            if df is None or len(df) < self.hv_window + 10:
                continue

            hv = historical_volatility(df["Close"], self.hv_window)
            if hv.dropna().empty:
                continue
            current_hv = float(hv.iloc[-1])
            if current_hv <= 0:
                continue

            iv = implied_vols[symbol]
            iv_hv_ratios[symbol] = iv / current_hv

        if len(iv_hv_ratios) < 5:
            return signals

        scores = pd.Series(iv_hv_ratios)
        ranks = scores.rank(pct=True)

        n_long = max(1, int((ranks <= self.long_pct).sum()))
        n_short = max(1, int((ranks >= self.short_pct).sum()))

        for symbol, pct_rank in ranks.items():
            if pct_rank <= self.long_pct:
                # Low IV/HV => long (options cheap, stock undervalued vol)
                strength = float(1.0 - pct_rank / self.long_pct)
                weight = 1.0 / n_long
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=min(strength, 1.0),
                    target_weight=weight,
                    metadata={"iv_hv_ratio": float(scores[symbol]),
                              "iv_hv_rank": float(pct_rank)},
                ))
            elif pct_rank >= self.short_pct:
                # High IV/HV => short
                strength = float((pct_rank - self.short_pct) / (1.0 - self.short_pct))
                weight = -1.0 / n_short
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.SHORT,
                    strength=min(strength, 1.0),
                    target_weight=weight,
                    metadata={"iv_hv_ratio": float(scores[symbol]),
                              "iv_hv_rank": float(pct_rank)},
                ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.hv_window + 30,
            need_options_chain=True,
        )


# ---------------------------------------------------------------------------
# Section 3.6 -- Multifactor Portfolio
# ---------------------------------------------------------------------------

class MultifactorPortfolioStrategy(Strategy):
    """Multifactor portfolio strategy (Section 3.6).

    Combine multiple factor scores -- momentum, value, quality (profitability),
    low-vol -- into a single composite score per stock.  Construct a
    long-short portfolio that goes long stocks with the highest composite
    score and short those with the lowest.

    Factor scores can be supplied externally via kwargs["factor_scores"]:
        dict[str, dict[str, float]] mapping factor_name -> {symbol: score}

    Otherwise the strategy computes its own estimates:
    - **Momentum**: 12-1 month return.
    - **Value**: 1-year return inversion (price-based proxy).
    - **Quality**: Gross profitability (if fundamentals available) or ROE proxy.
    - **Low-vol**: Inverse of 60-day realised vol.

    Parameters
    ----------
    symbols : list[str]
    factor_weights : dict[str, float]
        Weights per factor (default equal across momentum, value, quality, low_vol).
    long_pct / short_pct : float
        Percentile thresholds (default 0.8 / 0.2).
    momentum_period : int
        Momentum lookback in trading days (default 252).
    momentum_skip : int
        Days to skip (default 21).
    vol_window : int
        Volatility lookback (default 60).
    """

    name: str = "Multifactor Portfolio (3.6)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "factor_weights": {
                "momentum": 0.30,
                "value": 0.25,
                "quality": 0.20,
                "low_vol": 0.25,
            },
            "long_pct": 0.8,
            "short_pct": 0.2,
            "momentum_period": 252,
            "momentum_skip": 21,
            "vol_window": 60,
        }
        defaults.update(params)
        super().__init__(**defaults)

    # ------------------------------------------------------------------
    # Internal factor computation
    # ------------------------------------------------------------------

    def _compute_momentum(self, data: dict[str, pd.DataFrame]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for sym in self.symbols:
            df = data.get(sym)
            if df is None or len(df) < self.momentum_period + self.momentum_skip:
                continue
            close = df["Close"]
            end = len(close) - self.momentum_skip
            start = end - self.momentum_period
            if start < 0:
                continue
            scores[sym] = float(close.iloc[end] / close.iloc[start] - 1.0)
        return scores

    def _compute_value(
        self,
        data: dict[str, pd.DataFrame],
        fundamentals: dict[str, dict] | None,
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        for sym in self.symbols:
            if fundamentals and sym in fundamentals:
                fdata = fundamentals[sym]
                bv = fdata.get("book_value", 0)
                mcap = fdata.get("market_cap", 0)
                if mcap > 0 and bv:
                    scores[sym] = bv / mcap
                    continue
            # Fallback: inverse trailing return (cheap stocks = low recent return)
            df = data.get(sym)
            if df is None or len(df) < 252:
                continue
            close = df["Close"]
            scores[sym] = -(close.iloc[-1] / close.iloc[-252] - 1.0)
        return scores

    def _compute_quality(
        self,
        data: dict[str, pd.DataFrame],
        fundamentals: dict[str, dict] | None,
    ) -> dict[str, float]:
        scores: dict[str, float] = {}
        for sym in self.symbols:
            if fundamentals and sym in fundamentals:
                fdata = fundamentals[sym]
                revenue = fdata.get("revenue", fdata.get("sales", 0))
                total_assets = fdata.get("total_assets", 0)
                if total_assets > 0 and revenue:
                    scores[sym] = revenue / total_assets  # gross profitability proxy
                    continue
            # Fallback: Sharpe ratio over trailing period as quality proxy
            df = data.get(sym)
            if df is None or len(df) < 252:
                continue
            ret = df["Close"].pct_change().dropna()
            if ret.std() > 0:
                scores[sym] = float(ret.mean() / ret.std())
        return scores

    def _compute_low_vol(self, data: dict[str, pd.DataFrame]) -> dict[str, float]:
        scores: dict[str, float] = {}
        for sym in self.symbols:
            df = data.get(sym)
            if df is None or len(df) < self.vol_window + 10:
                continue
            vol = historical_volatility(df["Close"], self.vol_window)
            if vol.dropna().empty:
                continue
            v = float(vol.iloc[-1])
            scores[sym] = -v if v > 0 else 0.0  # higher is better (low vol)
        return scores

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        fundamentals: dict[str, dict] | None = kwargs.get("fundamentals")
        ext_factor_scores: dict[str, dict[str, float]] | None = kwargs.get("factor_scores")

        # Compute or retrieve factor scores
        factor_scores: dict[str, dict[str, float]] = {}

        if ext_factor_scores:
            factor_scores = ext_factor_scores
        else:
            factor_scores["momentum"] = self._compute_momentum(data)
            factor_scores["value"] = self._compute_value(data, fundamentals)
            factor_scores["quality"] = self._compute_quality(data, fundamentals)
            factor_scores["low_vol"] = self._compute_low_vol(data)

        # Rank within each factor and combine
        factor_ranks: dict[str, pd.Series] = {}
        for factor_name, raw_scores in factor_scores.items():
            if not raw_scores:
                continue
            s = pd.Series(raw_scores)
            factor_ranks[factor_name] = s.rank(pct=True)

        if not factor_ranks:
            return signals

        # Weighted composite
        composite: dict[str, float] = {}
        for sym in self.symbols:
            score = 0.0
            total_w = 0.0
            for factor_name, ranks_series in factor_ranks.items():
                if sym in ranks_series.index:
                    w = self.factor_weights.get(factor_name, 0.0)
                    score += w * float(ranks_series[sym])
                    total_w += w
            if total_w > 0:
                composite[sym] = score / total_w

        if len(composite) < 5:
            return signals

        comp_series = pd.Series(composite)
        final_ranks = comp_series.rank(pct=True)

        n_long = max(1, int((final_ranks >= self.long_pct).sum()))
        n_short = max(1, int((final_ranks <= self.short_pct).sum()))

        for sym, pct_rank in final_ranks.items():
            if pct_rank >= self.long_pct:
                strength = float((pct_rank - self.long_pct) / (1.0 - self.long_pct))
                weight = 1.0 / n_long
                signals.append(Signal(
                    timestamp=now,
                    symbol=sym,
                    signal_type=SignalType.LONG,
                    strength=min(strength, 1.0),
                    target_weight=weight,
                    metadata={
                        "composite_score": float(comp_series[sym]),
                        "percentile_rank": float(pct_rank),
                        "factor_ranks": {
                            fn: float(fr[sym]) for fn, fr in factor_ranks.items() if sym in fr.index
                        },
                    },
                ))
            elif pct_rank <= self.short_pct:
                strength = float((self.short_pct - pct_rank) / self.short_pct)
                weight = -1.0 / n_short
                signals.append(Signal(
                    timestamp=now,
                    symbol=sym,
                    signal_type=SignalType.SHORT,
                    strength=min(strength, 1.0),
                    target_weight=weight,
                    metadata={
                        "composite_score": float(comp_series[sym]),
                        "percentile_rank": float(pct_rank),
                        "factor_ranks": {
                            fn: float(fr[sym]) for fn, fr in factor_ranks.items() if sym in fr.index
                        },
                    },
                ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=max(self.momentum_period + self.momentum_skip, 252) + 30,
            need_fundamentals=True,
        )

"""Statistical arbitrage strategies from '151 Trading Strategies'.

Implements:
- StatArbOptimizationStrategy (Section 3.18): Optimize dollar-neutral portfolio
  weights to maximise alpha from a factor model.
- AlphaCombinationStrategy (Section 3.20): Combine multiple alpha signals with
  configurable weights into a composite portfolio.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.regression import ols_regression, pca_risk_factors

# ---------------------------------------------------------------------------
# Section 3.18 -- Statistical Arbitrage Optimization
# ---------------------------------------------------------------------------


class StatArbOptimizationStrategyConfig(Config):
    symbols: list[str]
    n_factors: int = 5
    lookback: int = 252
    max_gross_exposure: float = 2.0
    max_position_weight: float = 0.10
    alpha_lookback: int = 20


class StatArbOptimizationStrategy(Strategy[StatArbOptimizationStrategyConfig]):
    """Statistical arbitrage via portfolio optimisation (Section 3.18).

    Build a dollar-neutral, beta-neutral portfolio that maximises expected
    alpha.  The workflow is:
    1. Estimate expected returns using a factor model (PCA or supplied factors).
    2. Estimate the covariance matrix of returns.
    3. Solve a mean-variance optimisation for portfolio weights subject to
       the dollar-neutrality constraint (sum of weights = 0) and optional
       gross-exposure / position-size constraints.

    This is a simplified version using Lagrange multipliers rather than a
    full QP solver, which keeps the dependency footprint small.

    Parameters
    ----------
    symbols : list[str]
    n_factors : int
        Number of PCA factors (default 5).
    lookback : int
        Window for covariance / alpha estimation (default 252).
    max_gross_exposure : float
        Sum of |weights| cap (default 2.0, i.e. 100% long + 100% short).
    max_position_weight : float
        Maximum absolute weight per stock (default 0.1).
    alpha_lookback : int
        Lookback (days) for alpha signal (mean residual return) (default 20).
    """

    name: str = "Stat Arb Optimization (3.18)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Build returns matrix
        rets_dict: dict[str, pd.Series] = {}
        for sym in self.config.symbols:
            df = data.get(sym)
            if df is not None and len(df) >= self.config.lookback + 10:
                rets_dict[sym] = df["Close"].pct_change()
        if len(rets_dict) < 5:
            return signals

        ret_df = pd.DataFrame(rets_dict).dropna()
        if len(ret_df) < self.config.lookback:
            return signals

        ret_window = ret_df.iloc[-self.config.lookback :]
        syms = list(ret_window.columns)
        n = len(syms)

        # Factor model via PCA
        n_factors = min(self.config.n_factors, n - 1)
        factors, eigenvalues, loadings = pca_risk_factors(ret_window, n_factors)
        if factors.empty:
            return signals

        # Estimate alpha for each stock = mean residual over alpha_lookback
        alphas: dict[str, float] = {}
        for i, sym in enumerate(syms):
            result = ols_regression(ret_window[sym], factors)
            residuals = result["residuals"]
            if len(residuals) >= self.config.alpha_lookback:
                alphas[sym] = float(
                    residuals.iloc[-self.config.alpha_lookback :].mean()
                )

        if len(alphas) < 3:
            return signals

        alpha_vec = np.array([alphas.get(s, 0.0) for s in syms])

        # Covariance of residuals (idiosyncratic risk)
        resid_df = pd.DataFrame(index=ret_window.index)
        for sym in syms:
            result = ols_regression(ret_window[sym], factors)
            resid_df[sym] = result["residuals"]

        cov_resid = resid_df.cov().values
        # Regularize
        cov_resid += np.eye(n) * 1e-6

        # Mean-variance with dollar-neutral constraint: max alpha'w - (lambda/2) w' Sigma w
        # subject to sum(w) = 0.
        # Analytical solution with Lagrange multiplier for sum(w)=0:
        #   w* = Sigma^{-1} (alpha - lambda_eq * 1) / scaling
        # where lambda_eq = (1' Sigma^{-1} alpha) / (1' Sigma^{-1} 1)
        try:
            inv_cov = np.linalg.inv(cov_resid)
        except np.linalg.LinAlgError:
            inv_cov = np.linalg.pinv(cov_resid)

        ones = np.ones(n)
        lambda_eq = float(ones @ inv_cov @ alpha_vec) / float(ones @ inv_cov @ ones)
        raw_weights = inv_cov @ (alpha_vec - lambda_eq * ones)

        # Scale to max gross exposure
        gross = np.sum(np.abs(raw_weights))
        if gross > 0:
            raw_weights = raw_weights * self.config.max_gross_exposure / gross

        # Clip to position limits
        raw_weights = np.clip(
            raw_weights,
            -self.config.max_position_weight,
            self.config.max_position_weight,
        )

        # Re-centre to be dollar-neutral
        raw_weights -= raw_weights.mean()

        # Normalise gross exposure again
        gross = np.sum(np.abs(raw_weights))
        if gross > self.config.max_gross_exposure:
            raw_weights = raw_weights * self.config.max_gross_exposure / gross

        for i, sym in enumerate(syms):
            w = float(raw_weights[i])
            if abs(w) < 1e-6:
                continue
            sig_type = SignalType.LONG if w > 0 else SignalType.SHORT
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=sym,
                    signal_type=sig_type,
                    strength=min(abs(w) / self.config.max_position_weight, 1.0),
                    target_weight=w,
                    metadata={
                        "alpha": float(alphas.get(sym, 0.0)),
                        "raw_weight": w,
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


# ---------------------------------------------------------------------------
# Section 3.20 -- Alpha Combination
# ---------------------------------------------------------------------------


class AlphaCombinationStrategyConfig(Config):
    symbols: list[str]
    sub_strategies: list[Any] = []
    alpha_weights: list[Any] = []
    long_pct: float = 0.8
    short_pct: float = 0.2
    dollar_neutral: bool = True


class AlphaCombinationStrategy(Strategy[AlphaCombinationStrategyConfig]):
    """Combine multiple alpha signals into a single portfolio (Section 3.20).

    Each sub-strategy produces an alpha score per symbol.  This strategy
    aggregates them with configurable weights and constructs a dollar-neutral
    long-short portfolio.

    The alpha providers can be:
    1. Passed as Strategy instances via the *sub_strategies* parameter (each
       must implement generate_signals).
    2. Passed as pre-computed alpha dicts via kwargs["alpha_scores"]:
       list of dicts, each mapping symbol -> float score.

    Parameters
    ----------
    symbols : list[str]
    sub_strategies : list[Strategy]
        List of strategy objects that produce signals (default []).
    alpha_weights : list[float]
        Weight for each sub-strategy / alpha source (default equal-weight).
    long_pct / short_pct : float
        Top/bottom percentile thresholds (default 0.8 / 0.2).
    dollar_neutral : bool
        Enforce dollar-neutrality (default True).
    """

    name: str = "Alpha Combination (3.20)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Collect alpha scores from sub-strategies and/or kwargs
        all_alphas: list[dict[str, float]] = []

        for strat in self.config.sub_strategies:
            sub_signals = strat.generate_signals(data, **kwargs)
            alpha_dict: dict[str, float] = {}
            for sig in sub_signals:
                score = (
                    sig.strength
                    if sig.signal_type == SignalType.LONG
                    else -sig.strength
                )
                alpha_dict[sig.symbol] = score
            if alpha_dict:
                all_alphas.append(alpha_dict)

        # Pre-computed alpha scores
        ext_alphas: list[dict[str, float]] | None = kwargs.get("alpha_scores")
        if ext_alphas:
            all_alphas.extend(ext_alphas)

        if not all_alphas:
            return signals

        # Default equal weights
        weights = (
            self.config.alpha_weights
            if self.config.alpha_weights
            else [1.0 / len(all_alphas)] * len(all_alphas)
        )
        if len(weights) < len(all_alphas):
            weights.extend([1.0 / len(all_alphas)] * (len(all_alphas) - len(weights)))
        total_weight = sum(weights)
        if total_weight > 0:
            weights = [w / total_weight for w in weights]

        # Combine
        combined: dict[str, float] = {}
        for sym in self.config.symbols:
            score = 0.0
            for i, alpha_dict in enumerate(all_alphas):
                score += weights[i] * alpha_dict.get(sym, 0.0)
            combined[sym] = score

        if not combined:
            return signals

        scores = pd.Series(combined)
        # Remove symbols with no signal
        scores = scores[scores != 0.0]
        if scores.empty:
            return signals

        ranks = scores.rank(pct=True)

        # Determine portfolio weights
        n_long = max(1, int((ranks >= self.config.long_pct).sum()))
        n_short = max(1, int((ranks <= self.config.short_pct).sum()))

        for sym, pct_rank in ranks.items():
            sym = str(sym)
            if pct_rank >= self.config.long_pct:
                w = 1.0 / n_long
                if self.config.dollar_neutral:
                    w = 0.5 / n_long  # half capital long
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=sym,
                        signal_type=SignalType.LONG,
                        strength=float(scores[sym]),
                        target_weight=w,
                        metadata={
                            "composite_score": float(scores[sym]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )
            elif pct_rank <= self.config.short_pct:
                w = -1.0 / n_short
                if self.config.dollar_neutral:
                    w = -0.5 / n_short
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=sym,
                        signal_type=SignalType.SHORT,
                        strength=abs(float(scores[sym])),
                        target_weight=w,
                        metadata={
                            "composite_score": float(scores[sym]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        # Aggregate data requirements from sub-strategies
        max_lookback = 252
        need_fund = False
        for strat in self.config.sub_strategies:
            req = strat.required_data()
            max_lookback = max(max_lookback, req.lookback_days)
            need_fund = need_fund or req.need_fundamentals

        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=max_lookback,
            need_fundamentals=need_fund,
        )

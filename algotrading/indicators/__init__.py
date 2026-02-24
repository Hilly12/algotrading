"""Technical and quantitative indicators.

Shared across all strategy modules.
"""

from .moving_averages import (
    dema,
    ema,
    hp_filter,
    kama,
    ma_crossover_signal,
    sma,
    tema,
    wma,
)
from .options_math import (
    black_scholes_price,
    breakeven_points,
    delta,
    gamma,
    implied_volatility,
    multi_leg_payoff,
    option_payoff,
    rho,
    theta,
    vega,
)
from .regression import (
    effective_rank,
    fama_french_regression,
    ols_regression,
    pca_risk_factors,
    rolling_alpha,
    rolling_beta,
)
from .statistics import (
    adf_test,
    cointegration_test,
    correlation_matrix,
    find_cointegrated_pairs,
    hurst_exponent,
    rank_percentile,
    rolling_correlation,
    zscore,
)
from .volatility import (
    atr,
    bollinger_bands,
    ewma_volatility,
    garman_klass_volatility,
    historical_volatility,
    keltner_channels,
    parkinson_volatility,
    realized_volatility,
)

__all__ = [
    # Moving averages
    "dema",
    "ema",
    "hp_filter",
    "kama",
    "ma_crossover_signal",
    "sma",
    "tema",
    "wma",
    # Options math
    "black_scholes_price",
    "breakeven_points",
    "delta",
    "gamma",
    "implied_volatility",
    "multi_leg_payoff",
    "option_payoff",
    "rho",
    "theta",
    "vega",
    # Regression
    "effective_rank",
    "fama_french_regression",
    "ols_regression",
    "pca_risk_factors",
    "rolling_alpha",
    "rolling_beta",
    # Statistics
    "adf_test",
    "cointegration_test",
    "correlation_matrix",
    "find_cointegrated_pairs",
    "hurst_exponent",
    "rank_percentile",
    "rolling_correlation",
    "zscore",
    # Volatility
    "atr",
    "bollinger_bands",
    "ewma_volatility",
    "garman_klass_volatility",
    "historical_volatility",
    "keltner_channels",
    "parkinson_volatility",
    "realized_volatility",
]

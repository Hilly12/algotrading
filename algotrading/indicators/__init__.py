"""Technical and quantitative indicators.

Shared across all strategy modules.
"""

from .moving_averages import sma, ema, wma, dema, tema, hp_filter, kama, ma_crossover_signal
from .volatility import (
    historical_volatility,
    realized_volatility,
    parkinson_volatility,
    garman_klass_volatility,
    ewma_volatility,
    atr,
    bollinger_bands,
    keltner_channels,
)
from .regression import (
    ols_regression,
    rolling_beta,
    rolling_alpha,
    pca_risk_factors,
    effective_rank,
    fama_french_regression,
)
from .statistics import (
    cointegration_test,
    adf_test,
    hurst_exponent,
    correlation_matrix,
    rolling_correlation,
    zscore,
    rank_percentile,
    find_cointegrated_pairs,
)
from .options_math import (
    black_scholes_price,
    delta,
    gamma,
    theta,
    vega,
    rho,
    implied_volatility,
    option_payoff,
    multi_leg_payoff,
    breakeven_points,
)

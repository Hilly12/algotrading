"""Statistical indicators for pairs trading, mean reversion, and clustering."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd


def cointegration_test(series1: pd.Series, series2: pd.Series) -> dict:
    """Engle-Granger cointegration test between two price series.

    Returns dict with test_statistic, p_value, is_cointegrated, hedge_ratio, spread.
    """
    from statsmodels.tsa.stattools import coint

    aligned = pd.concat([series1, series2], axis=1).dropna()
    if len(aligned) < 30:
        return {
            "test_statistic": 0,
            "p_value": 1.0,
            "is_cointegrated": False,
            "hedge_ratio": 0,
            "spread": pd.Series(dtype=float),
        }

    s1 = aligned.iloc[:, 0]
    s2 = aligned.iloc[:, 1]

    score, p_value, _ = coint(s1, s2)

    # Hedge ratio via OLS
    beta = np.polyfit(s2, s1, 1)[0]
    spread = s1 - beta * s2

    return {
        "test_statistic": score,
        "p_value": p_value,
        "is_cointegrated": p_value < 0.05,
        "hedge_ratio": beta,
        "spread": spread,
    }


def adf_test(series: pd.Series) -> dict:
    """Augmented Dickey-Fuller test for stationarity."""
    from statsmodels.tsa.stattools import adfuller

    clean = series.dropna()
    if len(clean) < 20:
        return {"test_statistic": 0, "p_value": 1.0, "is_stationary": False}

    result = adfuller(clean)
    return {
        "test_statistic": result[0],
        "p_value": result[1],
        "is_stationary": result[1] < 0.05,
        "critical_values": result[4],
    }


def hurst_exponent(series: pd.Series, max_lag: int = 100) -> float:
    """Estimate Hurst exponent. H < 0.5: mean-reverting, H > 0.5: trending."""
    clean = series.dropna().values
    if len(clean) < max_lag:
        max_lag = len(clean) // 2

    lags = range(2, max_lag)
    tau = []
    for lag in lags:
        diffs = clean[lag:] - clean[:-lag]
        tau.append(np.std(diffs))

    if not tau or all(t == 0 for t in tau):
        return 0.5

    log_lags = np.log(list(lags))
    log_tau = np.log(tau)
    H = np.polyfit(log_lags, log_tau, 1)[0]
    return float(H)


def correlation_matrix(
    returns: pd.DataFrame,
    method: Literal["pearson", "kendall", "spearman"] = "pearson",
) -> pd.DataFrame:
    """Compute correlation matrix for asset returns."""
    return returns.corr(method=method)


def rolling_correlation(
    series1: pd.Series, series2: pd.Series, window: int = 60
) -> pd.Series:
    """Rolling correlation between two series."""
    return series1.rolling(window).corr(series2)


def zscore(series: pd.Series, window: int | None = None) -> pd.Series:
    """Z-score of a series. If window given, use rolling z-score."""
    if window:
        mean = series.rolling(window).mean()
        std = series.rolling(window).std()
    else:
        mean = series.mean()
        std = series.std()
    return (
        (series - mean) / std
        if std is not None
        and (isinstance(std, float) and std > 0 or isinstance(std, pd.Series))
        else series * 0
    )


def rank_percentile(series: pd.Series) -> pd.Series:
    """Cross-sectional rank as percentile (0 to 1)."""
    return series.rank(pct=True)


def find_cointegrated_pairs(
    prices: pd.DataFrame, p_value_threshold: float = 0.05
) -> list[tuple[str, str, float, float]]:
    """Find all cointegrated pairs in a price DataFrame.

    Returns list of (symbol1, symbol2, p_value, hedge_ratio).
    """
    symbols = prices.columns.tolist()
    pairs = []

    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            result = cointegration_test(prices[symbols[i]], prices[symbols[j]])
            if result["p_value"] < p_value_threshold:
                pairs.append(
                    (symbols[i], symbols[j], result["p_value"], result["hedge_ratio"])
                )

    return sorted(pairs, key=lambda x: x[2])

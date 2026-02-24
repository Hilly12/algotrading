"""Utility functions for the core module."""

from __future__ import annotations

import numpy as np
import pandas as pd


def returns(prices: pd.Series, periods: int = 1) -> pd.Series:
    """Calculate simple returns."""
    return prices.pct_change(periods).dropna()


def log_returns(prices: pd.Series, periods: int = 1) -> pd.Series:
    """Calculate log returns."""
    return np.log(prices / prices.shift(periods)).dropna()


def cumulative_returns(returns_series: pd.Series) -> pd.Series:
    """Calculate cumulative returns from a return series."""
    return (1 + returns_series).cumprod() - 1


def annualize_returns(
    total_return: float, n_days: int, trading_days: int = 252
) -> float:
    """Annualize a total return given the number of days."""
    if n_days <= 0:
        return 0.0
    years = n_days / trading_days
    return (1 + total_return) ** (1 / years) - 1


def annualize_volatility(vol: float, trading_days: int = 252) -> float:
    """Annualize daily volatility."""
    return vol * np.sqrt(trading_days)


def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    """Calculate rolling z-score."""
    mean = series.rolling(window).mean()
    std = series.rolling(window).std()
    return (series - mean) / std


def half_life(series: pd.Series) -> float:
    """Estimate half-life of mean reversion using OLS on lagged series."""
    lagged = series.shift(1).dropna()
    delta = series.diff().dropna()
    aligned = pd.concat([delta, lagged], axis=1).dropna()
    aligned.columns = ["delta", "lagged"]
    if len(aligned) < 3:
        return float("inf")
    beta = np.polyfit(aligned["lagged"], aligned["delta"], 1)[0]
    if beta >= 0:
        return float("inf")
    return -np.log(2) / beta

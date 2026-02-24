"""Moving average indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple Moving Average."""
    return series.rolling(window=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential Moving Average."""
    return series.ewm(span=span, adjust=False).mean()


def wma(series: pd.Series, window: int) -> pd.Series:
    """Weighted Moving Average (linearly weighted)."""
    weights = np.arange(1, window + 1, dtype=float)
    return series.rolling(window).apply(
        lambda x: np.dot(x, weights) / weights.sum(), raw=True
    )


def dema(series: pd.Series, span: int) -> pd.Series:
    """Double Exponential Moving Average."""
    e1 = ema(series, span)
    e2 = ema(e1, span)
    return 2 * e1 - e2


def tema(series: pd.Series, span: int) -> pd.Series:
    """Triple Exponential Moving Average."""
    e1 = ema(series, span)
    e2 = ema(e1, span)
    e3 = ema(e2, span)
    return 3 * e1 - 3 * e2 + e3


def hp_filter(series: pd.Series, lamb: float = 1600.0) -> tuple[pd.Series, pd.Series]:
    """Hodrick-Prescott filter.

    Returns (trend, cycle) components.
    Used in FX strategies from the paper (Section 8.1).
    """
    from statsmodels.tsa.filters.hp_filter import hpfilter

    cycle, trend = hpfilter(series.dropna(), lamb=lamb)
    return trend, cycle


def kama(
    series: pd.Series, window: int = 10, fast_span: int = 2, slow_span: int = 30
) -> pd.Series:
    """Kaufman Adaptive Moving Average."""
    fast_sc = 2.0 / (fast_span + 1)
    slow_sc = 2.0 / (slow_span + 1)

    result = pd.Series(index=series.index, dtype=float)
    result.iloc[:window] = np.nan
    result.iloc[window - 1] = series.iloc[window - 1]

    for i in range(window, len(series)):
        direction = abs(series.iloc[i] - series.iloc[i - window])
        volatility = series.diff().abs().iloc[i - window + 1 : i + 1].sum()
        if volatility == 0:
            er = 0
        else:
            er = direction / volatility
        sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
        result.iloc[i] = result.iloc[i - 1] + sc * (series.iloc[i] - result.iloc[i - 1])

    return result


def ma_crossover_signal(fast_ma: pd.Series, slow_ma: pd.Series) -> pd.Series:
    """Generate crossover signals: +1 when fast crosses above slow, -1 below, 0 otherwise."""
    signal = pd.Series(0, index=fast_ma.index)
    cross = fast_ma - slow_ma
    signal[cross > 0] = 1
    signal[cross < 0] = -1
    # Only keep actual crossover points
    changes = signal.diff()
    result = pd.Series(0, index=fast_ma.index)
    result[changes == 2] = 1  # crossed up
    result[changes == -2] = -1  # crossed down
    return result

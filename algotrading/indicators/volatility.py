"""Volatility indicators and estimators."""

from __future__ import annotations

import numpy as np
import pandas as pd


def historical_volatility(
    prices: pd.Series, window: int = 21, trading_days: int = 252
) -> pd.Series:
    """Annualized historical volatility from close prices."""
    log_returns = np.log(prices / prices.shift(1))
    return log_returns.rolling(window=window).std() * np.sqrt(trading_days)


def realized_volatility(
    prices: pd.Series, window: int = 21, trading_days: int = 252
) -> pd.Series:
    """Realized volatility (sum of squared log returns)."""
    log_returns = np.log(prices / prices.shift(1))
    return np.sqrt(
        (log_returns**2).rolling(window=window).sum() * (trading_days / window)
    )


def parkinson_volatility(
    high: pd.Series, low: pd.Series, window: int = 21, trading_days: int = 252
) -> pd.Series:
    """Parkinson volatility estimator using high-low range."""
    hl = np.log(high / low) ** 2
    return np.sqrt(hl.rolling(window=window).mean() / (4 * np.log(2)) * trading_days)


def garman_klass_volatility(
    open: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 21,
    trading_days: int = 252,
) -> pd.Series:
    """Garman-Klass volatility estimator."""
    hl = 0.5 * np.log(high / low) ** 2
    co = (2 * np.log(2) - 1) * np.log(close / open) ** 2
    gk = hl - co
    return np.sqrt(gk.rolling(window=window).mean() * trading_days)


def ewma_volatility(
    prices: pd.Series, span: int = 21, trading_days: int = 252
) -> pd.Series:
    """Exponentially weighted moving average volatility."""
    log_returns = np.log(prices / prices.shift(1))
    return log_returns.ewm(span=span).std() * np.sqrt(trading_days)


def atr(
    high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14
) -> pd.Series:
    """Average True Range."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=window).mean()


def bollinger_bands(
    prices: pd.Series, window: int = 20, num_std: float = 2.0
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Bollinger Bands. Returns (upper, middle, lower)."""
    middle = prices.rolling(window=window).mean()
    std = prices.rolling(window=window).std()
    upper = middle + num_std * std
    lower = middle - num_std * std
    return upper, middle, lower


def keltner_channels(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    ema_window: int = 20,
    atr_window: int = 14,
    multiplier: float = 2.0,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Keltner Channels. Returns (upper, middle, lower)."""
    from .moving_averages import ema as _ema

    middle = _ema(close, ema_window)
    atr_val = atr(high, low, close, atr_window)
    upper = middle + multiplier * atr_val
    lower = middle - multiplier * atr_val
    return upper, middle, lower

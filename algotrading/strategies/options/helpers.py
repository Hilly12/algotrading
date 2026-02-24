"""Shared helper functions for options strategies.

Provides utilities for strike selection, option chain filtering,
signal construction, and common entry condition checks used across
all options strategy implementations.
"""

from __future__ import annotations

import datetime as dt
from datetime import datetime

import numpy as np
import pandas as pd

from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.types import OptionChain, OptionQuote
from algotrading.indicators.volatility import historical_volatility

# ---------------------------------------------------------------------------
# Strike selection helpers
# ---------------------------------------------------------------------------


def get_underlying_price(data: dict[str, pd.DataFrame], symbol: str) -> float | None:
    """Extract the most recent close price for a symbol from OHLCV data."""
    df = data.get(symbol)
    if df is None or df.empty:
        return None
    return float(df["Close"].iloc[-1])


def get_atm_strike(
    chain: OptionChain, spot: float, option_type: str
) -> OptionQuote | None:
    """Return the at-the-money option closest to *spot*."""
    return chain.nearest_strike(spot, option_type)


def get_otm_call(
    chain: OptionChain, spot: float, offset: float = 0.05
) -> OptionQuote | None:
    """Return an OTM call with strike >= spot * (1 + offset).

    Falls back to the nearest call above the target if the exact strike
    is not available.
    """
    target = spot * (1 + offset)
    calls = sorted(chain.calls(), key=lambda q: q.strike)
    for c in calls:
        if c.strike >= target:
            return c
    return calls[-1] if calls else None


def get_otm_put(
    chain: OptionChain, spot: float, offset: float = 0.05
) -> OptionQuote | None:
    """Return an OTM put with strike <= spot * (1 - offset)."""
    target = spot * (1 - offset)
    puts = sorted(chain.puts(), key=lambda q: q.strike, reverse=True)
    for p in puts:
        if p.strike <= target:
            return p
    return puts[-1] if puts else None


def get_itm_call(
    chain: OptionChain, spot: float, offset: float = 0.05
) -> OptionQuote | None:
    """Return an ITM call with strike <= spot * (1 - offset)."""
    target = spot * (1 - offset)
    calls = sorted(chain.calls(), key=lambda q: q.strike, reverse=True)
    for c in calls:
        if c.strike <= target:
            return c
    return calls[-1] if calls else None


def get_itm_put(
    chain: OptionChain, spot: float, offset: float = 0.05
) -> OptionQuote | None:
    """Return an ITM put with strike >= spot * (1 + offset)."""
    target = spot * (1 + offset)
    puts = sorted(chain.puts(), key=lambda q: q.strike)
    for p in puts:
        if p.strike >= target:
            return p
    return puts[-1] if puts else None


def get_strike_by_delta(
    chain: OptionChain,
    target_delta: float,
    option_type: str,
) -> OptionQuote | None:
    """Select an option closest to a target delta value."""
    candidates = chain.calls() if option_type == "call" else chain.puts()
    candidates = [q for q in candidates if q.delta is not None]
    if not candidates:
        return None
    return min(candidates, key=lambda q: abs((q.delta or 0) - target_delta))


def select_strikes_for_butterfly(
    chain: OptionChain,
    spot: float,
    option_type: str,
    wing_offset: float = 0.05,
) -> tuple[OptionQuote | None, OptionQuote | None, OptionQuote | None]:
    """Select K1 < K2 < K3 for a butterfly spread.

    K2 is ATM, K1 and K3 are equidistant wings.
    Returns (lower_wing, body, upper_wing).
    """
    body = chain.nearest_strike(spot, option_type)
    if body is None:
        return None, None, None

    lower_target = spot * (1 - wing_offset)
    upper_target = spot * (1 + wing_offset)

    candidates = chain.calls() if option_type == "call" else chain.puts()
    candidates_sorted = sorted(candidates, key=lambda q: q.strike)

    lower = min(
        candidates_sorted, key=lambda q: abs(q.strike - lower_target), default=None
    )
    upper = min(
        candidates_sorted, key=lambda q: abs(q.strike - upper_target), default=None
    )

    return lower, body, upper


def select_strikes_for_condor(
    chain: OptionChain,
    spot: float,
    option_type: str,
    inner_offset: float = 0.03,
    outer_offset: float = 0.06,
) -> tuple[
    OptionQuote | None, OptionQuote | None, OptionQuote | None, OptionQuote | None
]:
    """Select K1 < K2 < K3 < K4 for a condor spread.

    K2 and K3 are inner strikes, K1 and K4 are outer wings.
    Returns (K1, K2, K3, K4).
    """
    candidates = chain.calls() if option_type == "call" else chain.puts()
    if not candidates:
        return None, None, None, None

    candidates_sorted = sorted(candidates, key=lambda q: q.strike)

    k1_target = spot * (1 - outer_offset)
    k2_target = spot * (1 - inner_offset)
    k3_target = spot * (1 + inner_offset)
    k4_target = spot * (1 + outer_offset)

    k1 = min(candidates_sorted, key=lambda q: abs(q.strike - k1_target), default=None)
    k2 = min(candidates_sorted, key=lambda q: abs(q.strike - k2_target), default=None)
    k3 = min(candidates_sorted, key=lambda q: abs(q.strike - k3_target), default=None)
    k4 = min(candidates_sorted, key=lambda q: abs(q.strike - k4_target), default=None)

    return k1, k2, k3, k4


def find_option_by_strike(
    chain: OptionChain,
    strike: float,
    option_type: str,
) -> OptionQuote | None:
    """Find an option at an exact strike price in the chain."""
    matches = chain.at_strike(strike, option_type)
    return matches[0] if matches else None


def find_nearest_to_target(
    chain: OptionChain,
    target_strike: float,
    option_type: str,
) -> OptionQuote | None:
    """Find the option with strike closest to a target value."""
    candidates = chain.calls() if option_type == "call" else chain.puts()
    if not candidates:
        return None
    return min(candidates, key=lambda q: abs(q.strike - target_strike))


# ---------------------------------------------------------------------------
# Implied-volatility helpers
# ---------------------------------------------------------------------------


def chain_average_iv(chain: OptionChain) -> float | None:
    """Compute the average implied volatility across the option chain.

    Only considers quotes with a non-None implied_vol.
    """
    ivs = [
        q.implied_vol
        for q in chain.quotes
        if q.implied_vol is not None and q.implied_vol > 0
    ]
    if not ivs:
        return None
    return float(np.mean(ivs))


def compute_iv_rank(
    data: dict[str, pd.DataFrame],
    symbol: str,
    current_iv: float,
    lookback: int = 252,
) -> float | None:
    """Compute IV rank: where current IV stands within its 1-year range.

    Returns a value in [0, 1] or None if insufficient data.
    """
    df = data.get(symbol)
    if df is None or len(df) < lookback:
        return None
    hv = historical_volatility(df["Close"], window=21)
    hv_window = hv.iloc[-lookback:]
    hv_min = hv_window.min()
    hv_max = hv_window.max()
    if hv_max == hv_min:
        return 0.5
    return float((current_iv - hv_min) / (hv_max - hv_min))


def compute_iv_percentile(
    data: dict[str, pd.DataFrame],
    symbol: str,
    current_iv: float,
    lookback: int = 252,
) -> float | None:
    """Compute IV percentile: % of days in the lookback where IV was lower.

    Returns a value in [0, 1] or None if insufficient data.
    """
    df = data.get(symbol)
    if df is None or len(df) < lookback:
        return None
    hv = historical_volatility(df["Close"], window=21).dropna()
    if hv.empty:
        return None
    return float((hv.iloc[-lookback:] < current_iv).mean())


# ---------------------------------------------------------------------------
# Entry-condition checkers
# ---------------------------------------------------------------------------


def is_bullish_trend(
    data: dict[str, pd.DataFrame],
    symbol: str,
    short_window: int = 20,
    long_window: int = 50,
) -> bool:
    """Check if the underlying is in a bullish trend (SMA crossover)."""
    df = data.get(symbol)
    if df is None or len(df) < long_window:
        return False
    closes = df["Close"]
    short_ma = closes.rolling(short_window).mean()
    long_ma = closes.rolling(long_window).mean()
    return bool(short_ma.iloc[-1] > long_ma.iloc[-1])


def is_bearish_trend(
    data: dict[str, pd.DataFrame],
    symbol: str,
    short_window: int = 20,
    long_window: int = 50,
) -> bool:
    """Check if the underlying is in a bearish trend (SMA crossover)."""
    df = data.get(symbol)
    if df is None or len(df) < long_window:
        return False
    closes = df["Close"]
    short_ma = closes.rolling(short_window).mean()
    long_ma = closes.rolling(long_window).mean()
    return bool(short_ma.iloc[-1] < long_ma.iloc[-1])


def is_high_iv_environment(
    chain: OptionChain,
    data: dict[str, pd.DataFrame],
    symbol: str,
    threshold: float = 0.5,
) -> bool:
    """Return True if implied vol is in the upper portion of its range.

    *threshold* is an IV rank cutoff (default 0.50 = top half).
    """
    avg_iv = chain_average_iv(chain)
    if avg_iv is None:
        return False
    rank = compute_iv_rank(data, symbol, avg_iv)
    if rank is None:
        return False
    return rank >= threshold


def is_low_iv_environment(
    chain: OptionChain,
    data: dict[str, pd.DataFrame],
    symbol: str,
    threshold: float = 0.3,
) -> bool:
    """Return True if implied vol is in the lower portion of its range."""
    avg_iv = chain_average_iv(chain)
    if avg_iv is None:
        return False
    rank = compute_iv_rank(data, symbol, avg_iv)
    if rank is None:
        return False
    return rank <= threshold


def is_neutral_outlook(
    data: dict[str, pd.DataFrame],
    symbol: str,
    window: int = 20,
    threshold: float = 0.02,
) -> bool:
    """Return True if the underlying has been range-bound recently."""
    df = data.get(symbol)
    if df is None or len(df) < window:
        return False
    closes = df["Close"].iloc[-window:]
    pct_range = (closes.max() - closes.min()) / closes.mean()
    return bool(pct_range < threshold)


# ---------------------------------------------------------------------------
# Option symbol construction
# ---------------------------------------------------------------------------


def make_option_symbol(underlying: str, quote: OptionQuote) -> str:
    """Construct a human-readable option symbol from an OptionQuote.

    Format: UNDERLYING_YYMMDD_STRIKE_TYPE
    Falls back to the quote's own symbol if available.
    """
    if quote.symbol:
        return quote.symbol
    expiry_str = quote.expiry.strftime("%y%m%d")
    opt_char = "C" if quote.option_type == "call" else "P"
    return f"{underlying}_{expiry_str}_{quote.strike:.2f}_{opt_char}"


# ---------------------------------------------------------------------------
# Signal construction helpers
# ---------------------------------------------------------------------------


def build_signal(
    underlying: str,
    signal_type: SignalType,
    legs: list[SignalLeg],
    strength: float = 1.0,
    metadata: dict | None = None,
    timestamp: datetime | None = None,
) -> Signal:
    """Build a multi-leg Signal with sensible defaults."""
    return Signal(
        timestamp=datetime.now(tz=dt.timezone.utc) if timestamp is None else timestamp,
        symbol=underlying,
        signal_type=signal_type,
        strength=strength,
        legs=legs,
        metadata=metadata or {},
    )


def make_leg(
    symbol: str,
    signal_type: SignalType,
    ratio: float = 1.0,
    price_target: float | None = None,
    metadata: dict | None = None,
) -> SignalLeg:
    """Convenience wrapper for creating a SignalLeg."""
    return SignalLeg(
        symbol=symbol,
        signal_type=signal_type,
        ratio=ratio,
        price_target=price_target,
        metadata=metadata or {},
    )


def mid_price(quote: OptionQuote) -> float:
    """Compute the mid price of an option quote."""
    if quote.bid > 0 and quote.ask > 0:
        return (quote.bid + quote.ask) / 2.0
    return quote.last


# ---------------------------------------------------------------------------
# Expiry filtering
# ---------------------------------------------------------------------------


def filter_chain_by_dte(
    chain: OptionChain,
    min_dte: int = 20,
    max_dte: int = 60,
) -> list[OptionQuote]:
    """Filter option quotes by days to expiration."""
    now = chain.timestamp
    results: list[OptionQuote] = []
    for q in chain.quotes:
        dte = (q.expiry - now).days
        if min_dte <= dte <= max_dte:
            results.append(q)
    return results


def get_near_term_expiry(chain: OptionChain, min_dte: int = 20) -> datetime | None:
    """Get the nearest expiry that is at least *min_dte* days out."""
    now = chain.timestamp
    expiries = sorted({q.expiry for q in chain.quotes})
    for exp in expiries:
        if (exp - now).days >= min_dte:
            return exp
    return expiries[-1] if expiries else None


def get_far_term_expiry(chain: OptionChain, min_dte: int = 45) -> datetime | None:
    """Get an expiry at least *min_dte* days out (for calendar spreads)."""
    now = chain.timestamp
    expiries = sorted({q.expiry for q in chain.quotes})
    for exp in expiries:
        if (exp - now).days >= min_dte:
            return exp
    return expiries[-1] if expiries else None


def filter_chain_by_expiry(chain: OptionChain, expiry: datetime) -> list[OptionQuote]:
    """Return only quotes matching a specific expiry date."""
    return [q for q in chain.quotes if q.expiry == expiry]

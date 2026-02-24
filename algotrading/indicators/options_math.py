"""Options pricing, Greeks, and implied volatility calculations."""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def black_scholes_price(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call"
) -> float:
    """Black-Scholes option price.

    Args:
        S: Spot price
        K: Strike price
        T: Time to expiry in years
        r: Risk-free rate
        sigma: Volatility
        option_type: "call" or "put"
    """
    if T <= 0 or sigma <= 0:
        if option_type == "call":
            return max(S - K, 0)
        return max(K - S, 0)

    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def delta(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call"
) -> float:
    """Option delta."""
    if T <= 0 or sigma <= 0:
        if option_type == "call":
            return 1.0 if S > K else 0.0
        return -1.0 if S < K else 0.0

    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    if option_type == "call":
        return norm.cdf(d1)
    return norm.cdf(d1) - 1


def gamma(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Option gamma (same for calls and puts)."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    return norm.pdf(d1) / (S * sigma * np.sqrt(T))


def theta(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call"
) -> float:
    """Option theta (per day)."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    common = -(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
    if option_type == "call":
        return (common - r * K * np.exp(-r * T) * norm.cdf(d2)) / 365
    return (common + r * K * np.exp(-r * T) * norm.cdf(-d2)) / 365


def vega(S: float, K: float, T: float, r: float, sigma: float) -> float:
    """Option vega (per 1% change in vol)."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d1 = (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    return S * norm.pdf(d1) * np.sqrt(T) / 100


def rho(
    S: float, K: float, T: float, r: float, sigma: float, option_type: str = "call"
) -> float:
    """Option rho."""
    if T <= 0 or sigma <= 0:
        return 0.0
    d2 = (np.log(S / K) + (r - sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    if option_type == "call":
        return K * T * np.exp(-r * T) * norm.cdf(d2) / 100
    return -K * T * np.exp(-r * T) * norm.cdf(-d2) / 100


def implied_volatility(
    market_price: float,
    S: float,
    K: float,
    T: float,
    r: float,
    option_type: str = "call",
) -> float:
    """Calculate implied volatility using Brent's method."""
    if T <= 0:
        return 0.0

    intrinsic = max(S - K, 0) if option_type == "call" else max(K - S, 0)
    if market_price <= intrinsic:
        return 0.0

    def objective(sigma):
        return black_scholes_price(S, K, T, r, sigma, option_type) - market_price

    try:
        return brentq(objective, 0.001, 5.0)
    except (ValueError, RuntimeError):
        return 0.0


def option_payoff(
    S: float, K: float, premium: float, option_type: str, position: str = "long"
) -> float:
    """Calculate option payoff at expiration.

    Args:
        S: Price at expiration
        K: Strike price
        premium: Premium paid (positive) or received (negative)
        option_type: "call" or "put"
        position: "long" or "short"
    """
    if option_type == "call":
        intrinsic = max(S - K, 0)
    else:
        intrinsic = max(K - S, 0)

    if position == "long":
        return intrinsic - premium
    return premium - intrinsic


def multi_leg_payoff(
    S: float,
    legs: list[dict],
) -> float:
    """Calculate payoff of a multi-leg options position.

    Each leg is a dict with: strike, premium, option_type, position, quantity.
    """
    total = 0.0
    for leg in legs:
        payoff = option_payoff(
            S,
            leg["strike"],
            leg["premium"],
            leg["option_type"],
            leg["position"],
        )
        total += payoff * leg.get("quantity", 1)
    return total


def breakeven_points(
    legs: list[dict], price_range: tuple[float, float] = (0, 500), step: float = 0.01
) -> list[float]:
    """Find breakeven points for a multi-leg position."""
    prices = np.arange(price_range[0], price_range[1], step)
    payoffs = [multi_leg_payoff(p, legs) for p in prices]

    breakevens = []
    for i in range(1, len(payoffs)):
        if payoffs[i - 1] * payoffs[i] < 0:  # sign change
            breakevens.append(round(prices[i], 2))
    return breakevens

"""Volatility strategies from '151 Trading Strategies'."""

from .carry import HedgedVolatilityCarryStrategy, VolatilityCarryStrategy
from .risk_premium import GammaHedgedVRPStrategy, VolatilityRiskPremiumStrategy
from .skew import VolSkewRiskReversalStrategy
from .variance_swaps import VarianceSwapStrategy
from .vix import VIXFuturesBasisStrategy

__all__ = [
    "VIXFuturesBasisStrategy",
    "VolatilityCarryStrategy",
    "HedgedVolatilityCarryStrategy",
    "VolatilityRiskPremiumStrategy",
    "GammaHedgedVRPStrategy",
    "VolSkewRiskReversalStrategy",
    "VarianceSwapStrategy",
]

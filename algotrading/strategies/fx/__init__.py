"""FX strategies from '151 Trading Strategies'."""

from .carry import DollarCarryStrategy, FXCarryStrategy, HighMinusLowCarryStrategy
from .momentum import FXMomentumCarryStrategy
from .moving_average import HPFilterMovingAverageStrategy
from .triangular_arb import TriangularArbitrageStrategy

__all__ = [
    "HPFilterMovingAverageStrategy",
    "FXCarryStrategy",
    "HighMinusLowCarryStrategy",
    "DollarCarryStrategy",
    "FXMomentumCarryStrategy",
    "TriangularArbitrageStrategy",
]

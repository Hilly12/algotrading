"""Stock strategies from '151 Trading Strategies'.

Sections 3.1 through 3.20 of the paper, covering momentum, value, volatility,
mean reversion, moving averages, technical patterns, pairs trading, statistical
arbitrage, event-driven, machine-learning, and market-making strategies.
"""

from algotrading.strategies.stocks.event_driven import MergerArbStrategy
from algotrading.strategies.stocks.low_vol import (
    ImpliedVolStrategy,
    LowVolatilityStrategy,
    MultifactorPortfolioStrategy,
)
from algotrading.strategies.stocks.market_making import MarketMakingStrategy
from algotrading.strategies.stocks.mean_reversion import (
    MeanReversionMultiCluster,
    MeanReversionSingleCluster,
    MeanReversionWeightedRegression,
)
from algotrading.strategies.stocks.ml_knn import KNNStrategy
from algotrading.strategies.stocks.momentum import (
    EarningsMomentumStrategy,
    PriceMomentumStrategy,
    ResidualMomentumStrategy,
)
from algotrading.strategies.stocks.moving_average import (
    SingleMAStrategy,
    ThreeMAStrategy,
    TwoMAStrategy,
)
from algotrading.strategies.stocks.pairs import PairsTradingStrategy
from algotrading.strategies.stocks.stat_arb import (
    AlphaCombinationStrategy,
    StatArbOptimizationStrategy,
)
from algotrading.strategies.stocks.technical import (
    ChannelBreakoutStrategy,
    SupportResistanceStrategy,
)
from algotrading.strategies.stocks.value import ValueStrategy

__all__ = [
    # Momentum (3.1, 3.2, 3.7)
    "PriceMomentumStrategy",
    "EarningsMomentumStrategy",
    "ResidualMomentumStrategy",
    # Value (3.3)
    "ValueStrategy",
    # Low-vol & Multifactor (3.4, 3.5, 3.6)
    "LowVolatilityStrategy",
    "ImpliedVolStrategy",
    "MultifactorPortfolioStrategy",
    # Mean Reversion (3.9, 3.9.1, 3.10)
    "MeanReversionSingleCluster",
    "MeanReversionMultiCluster",
    "MeanReversionWeightedRegression",
    # Moving Averages (3.11, 3.12, 3.13)
    "SingleMAStrategy",
    "TwoMAStrategy",
    "ThreeMAStrategy",
    # Technical (3.14, 3.15)
    "SupportResistanceStrategy",
    "ChannelBreakoutStrategy",
    # Pairs Trading (3.8)
    "PairsTradingStrategy",
    # Event-Driven (3.16)
    "MergerArbStrategy",
    # ML / KNN (3.17)
    "KNNStrategy",
    # Statistical Arbitrage (3.18, 3.20)
    "StatArbOptimizationStrategy",
    "AlphaCombinationStrategy",
    # Market Making (3.19)
    "MarketMakingStrategy",
]

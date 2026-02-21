"""AlgoTrading — 151 Trading Strategies Library.

A comprehensive algorithmic trading library implementing 130+ strategies
across stocks, options, ETFs, futures, FX, crypto, fixed income, volatility,
commodities, and more. Supports both backtesting and live trading with a
broker-agnostic design and pluggable data layer.
"""

from .core.strategy import Strategy, DataRequirements
from .core.signal import Signal, SignalLeg, SignalType
from .core.types import AssetClass, Timeframe, Asset, Side, OrderType
from .core.portfolio import Portfolio
from .core.risk import RiskManager, RiskLimits
from .core.position import Position, Trade
from .data.base import DataProvider
from .data.yahoo import YahooDataProvider
from .data.csv_provider import CSVDataProvider
from .broker.base import Broker
from .broker.simulated import SimulatedBroker
from .broker.models import Order, Fill
from .engine.backtest import Backtester, BacktestResult
from .engine.live import LiveTrader
from .engine.metrics import compute_metrics, PerformanceMetrics

__version__ = "0.1.0"

__all__ = [
    # Core
    "Strategy",
    "DataRequirements",
    "Signal",
    "SignalLeg",
    "SignalType",
    "AssetClass",
    "Timeframe",
    "Asset",
    "Side",
    "OrderType",
    "Portfolio",
    "Position",
    "Trade",
    "RiskManager",
    "RiskLimits",
    # Data
    "DataProvider",
    "YahooDataProvider",
    "CSVDataProvider",
    # Broker
    "Broker",
    "SimulatedBroker",
    "Order",
    "Fill",
    # Engine
    "Backtester",
    "BacktestResult",
    "LiveTrader",
    "compute_metrics",
    "PerformanceMetrics",
]

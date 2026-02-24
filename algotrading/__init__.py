"""AlgoTrading — 151 Trading Strategies Library.

A comprehensive algorithmic trading library implementing 130+ strategies
across stocks, options, ETFs, futures, FX, crypto, fixed income, volatility,
commodities, and more. Supports both backtesting and live trading with a
broker-agnostic design and pluggable data layer.
"""

from .broker.base import Broker
from .broker.models import Fill, Order
from .broker.simulated import SimulatedBroker
from .core.portfolio import Portfolio
from .core.position import Position, Trade
from .core.risk import RiskLimits, RiskManager
from .core.signal import Signal, SignalLeg, SignalType
from .core.strategy import DataRequirements, Strategy
from .core.market_data import (
    Announcement,
    BondInfo,
    ConvertibleInfo,
    Deal,
    DividendData,
    FundamentalData,
    InflationData,
    InflationForecast,
    MacroIndicators,
    MBSInfo,
    TrancheData,
)
from .core.types import Asset, AssetClass, OrderType, Side, Timeframe
from .data.base import DataProvider
from .data.csv_provider import CSVDataProvider
from .data.yahoo import YahooDataProvider
from .engine.backtest import Backtester, BacktestResult
from .engine.live import LiveTrader
from .engine.metrics import PerformanceMetrics, compute_metrics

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
    # Market data models
    "BondInfo",
    "FundamentalData",
    "ConvertibleInfo",
    "MBSInfo",
    "TrancheData",
    "Deal",
    "Announcement",
    "InflationData",
    "InflationForecast",
    "DividendData",
    "MacroIndicators",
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

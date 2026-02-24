"""Futures trading strategies from '151 Trading Strategies'."""

from .calendar_spread import CalendarSpreadStrategy
from .contrarian import ContrarianStrategy, MarketActivityContrarianStrategy
from .hedging import CrossHedgeStrategy, InterestRateHedgeStrategy, OptimalHedgeStrategy
from .trend_following import TrendFollowingStrategy

__all__ = [
    "OptimalHedgeStrategy",
    "CrossHedgeStrategy",
    "InterestRateHedgeStrategy",
    "CalendarSpreadStrategy",
    "ContrarianStrategy",
    "MarketActivityContrarianStrategy",
    "TrendFollowingStrategy",
]

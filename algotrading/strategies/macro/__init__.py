"""Macro strategies from '151 Trading Strategies'."""

from .announcements import EconomicAnnouncementStrategy
from .inflation import MacroInflationHedgeStrategy
from .momentum import MacroMomentumStrategy

__all__ = [
    "MacroMomentumStrategy",
    "MacroInflationHedgeStrategy",
    "EconomicAnnouncementStrategy",
]

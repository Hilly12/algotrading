"""Structured product strategies from '151 Trading Strategies'."""

from .cdo import (
    CDSHedgeStrategy,
    CurveTradeStrategy,
    EquityTrancheIndexHedge,
    SeniorMezzanineIndexHedge,
    TrancheHedgeStrategy,
)
from .mbs import MBSTradingStrategy

__all__ = [
    "EquityTrancheIndexHedge",
    "SeniorMezzanineIndexHedge",
    "TrancheHedgeStrategy",
    "CDSHedgeStrategy",
    "CurveTradeStrategy",
    "MBSTradingStrategy",
]

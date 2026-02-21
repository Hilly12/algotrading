"""Miscellaneous strategies from '151 Trading Strategies'."""

from .cash import LiquidityManagementStrategy, REPOStrategy
from .energy import SparkSpreadStrategy
from .inflation import InflationSwapStrategy, TIPSTreasuryArbStrategy
from .tax_arb import CrossBorderTaxArbStrategy, MunicipalBondTaxArbStrategy

__all__ = [
    "InflationSwapStrategy",
    "TIPSTreasuryArbStrategy",
    "SparkSpreadStrategy",
    "MunicipalBondTaxArbStrategy",
    "CrossBorderTaxArbStrategy",
    "REPOStrategy",
    "LiquidityManagementStrategy",
]

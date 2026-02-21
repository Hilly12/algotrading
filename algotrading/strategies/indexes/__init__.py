"""Index trading strategies from '151 Trading Strategies' (Sections 6.2-6.5)."""

from .arbitrage import CashAndCarryArbitrage, IntradayETFArbitrage
from .dispersion import DispersionTrading, SubsetDispersion
from .vol_targeting import VolatilityTargeting

__all__ = [
    "CashAndCarryArbitrage",
    "IntradayETFArbitrage",
    "DispersionTrading",
    "SubsetDispersion",
    "VolatilityTargeting",
]

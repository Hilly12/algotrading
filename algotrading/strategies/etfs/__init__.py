"""ETF trading strategies from '151 Trading Strategies' (Sections 4.1-4.6)."""

from .rotation import SectorMomentumRotation, MAFilteredRotation, DualMomentumRotation
from .alpha_rotation import AlphaRotation, RSquaredRotation
from .mean_reversion import ETFMeanReversion
from .leveraged import LeveragedETFDecay
from .trend_following import MultiAssetTrendFollowing

__all__ = [
    "SectorMomentumRotation",
    "MAFilteredRotation",
    "DualMomentumRotation",
    "AlphaRotation",
    "RSquaredRotation",
    "ETFMeanReversion",
    "LeveragedETFDecay",
    "MultiAssetTrendFollowing",
]

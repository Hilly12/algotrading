"""Fixed Income strategies from '151 Trading Strategies'."""

from .arbitrage import CDSBasisArbStrategy, SwapSpreadArbStrategy
from .butterfly import (
    DollarDurationNeutralButterfly,
    FiftyFiftyButterfly,
    MaturityWeightedButterfly,
    RegressionWeightedButterfly,
)
from .factors import CarryFactorStrategy, LowRiskFactorStrategy, ValueFactorStrategy
from .immunization import BondImmunizationStrategy
from .portfolio import (
    BarbellPortfolioStrategy,
    BulletPortfolioStrategy,
    LadderPortfolioStrategy,
)
from .yield_curve import RollingDownYieldCurveStrategy, YieldCurveSpreadStrategy

__all__ = [
    "BulletPortfolioStrategy",
    "BarbellPortfolioStrategy",
    "LadderPortfolioStrategy",
    "BondImmunizationStrategy",
    "DollarDurationNeutralButterfly",
    "FiftyFiftyButterfly",
    "RegressionWeightedButterfly",
    "MaturityWeightedButterfly",
    "LowRiskFactorStrategy",
    "ValueFactorStrategy",
    "CarryFactorStrategy",
    "RollingDownYieldCurveStrategy",
    "YieldCurveSpreadStrategy",
    "CDSBasisArbStrategy",
    "SwapSpreadArbStrategy",
]

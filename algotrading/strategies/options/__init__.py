"""Options strategies from '151 Trading Strategies' (Section 2).

This package implements strategies 2.2 through 2.57 covering:
- Covered and protective strategies (2.2-2.5)
- Vertical spreads (2.6-2.9)
- Synthetic forwards and combos (2.10-2.13)
- Ladders / Christmas trees (2.14-2.17)
- Calendar and diagonal spreads (2.18-2.21)
- Volatility strategies: straddles, strangles, guts, synthetics (2.22-2.35)
- Ratio spreads and backspreads (2.36-2.39)
- Butterfly spreads (2.40-2.45)
- Condor spreads (2.46-2.51)
- Box spread (2.52)
- Collars and seagulls (2.53-2.57)
"""

# 2.2 - 2.3: Covered strategies
# 2.52: Box spread
from .box import LongBox

# 2.40 - 2.45: Butterfly spreads
from .butterfly import (
    LongCallButterfly,
    LongIronButterfly,
    LongPutButterfly,
    ModifiedCallButterfly,
    ModifiedPutButterfly,
    ShortCallButterfly,
    ShortIronButterfly,
    ShortPutButterfly,
)

# 2.18 - 2.21: Calendar and diagonal spreads
from .calendar import (
    CalendarCallSpread,
    CalendarPutSpread,
    DiagonalCallSpread,
    DiagonalPutSpread,
)

# 2.53 - 2.57: Collars and seagulls
from .collar import (
    BearishLongSeagull,
    BearishShortSeagull,
    BullishLongSeagull,
    BullishShortSeagull,
    Collar,
)

# 2.46 - 2.51: Condor spreads
from .condor import (
    LongCallCondor,
    LongIronCondor,
    LongPutCondor,
    ShortCallCondor,
    ShortIronCondor,
    ShortPutCondor,
)
from .covered import CoveredCall, CoveredPut

# 2.14 - 2.17: Ladders
from .ladders import BearCallLadder, BearPutLadder, BullCallLadder, BullPutLadder

# 2.4 - 2.5: Protective strategies
from .protective import ProtectiveCall, ProtectivePut

# 2.36 - 2.39: Ratio spreads
from .ratio import (
    CallRatioBackspread,
    PutRatioBackspread,
    RatioCallSpread,
    RatioPutSpread,
)

# 2.6 - 2.9: Vertical spreads
from .spreads import BearCallSpread, BearPutSpread, BullCallSpread, BullPutSpread

# 2.10 - 2.13: Synthetic forwards and combos
from .synthetics import (
    LongCombo,
    LongSyntheticForward,
    ShortCombo,
    ShortSyntheticForward,
)

# 2.22 - 2.35: Volatility strategies
from .volatility import (
    CoveredShortStraddle,
    CoveredShortStrangle,
    LongCallSyntheticStraddle,
    LongGuts,
    LongPutSyntheticStraddle,
    LongStraddle,
    LongStrangle,
    ShortCallSyntheticStraddle,
    ShortGuts,
    ShortPutSyntheticStraddle,
    ShortStraddle,
    ShortStrangle,
    Strap,
    Strip,
)

__all__ = [
    # Covered (2.2-2.3)
    "CoveredCall",
    "CoveredPut",
    # Protective (2.4-2.5)
    "ProtectivePut",
    "ProtectiveCall",
    # Vertical spreads (2.6-2.9)
    "BullCallSpread",
    "BullPutSpread",
    "BearCallSpread",
    "BearPutSpread",
    # Synthetic forwards / combos (2.10-2.13)
    "LongSyntheticForward",
    "ShortSyntheticForward",
    "LongCombo",
    "ShortCombo",
    # Ladders (2.14-2.17)
    "BullCallLadder",
    "BullPutLadder",
    "BearCallLadder",
    "BearPutLadder",
    # Calendar / diagonal (2.18-2.21)
    "CalendarCallSpread",
    "CalendarPutSpread",
    "DiagonalCallSpread",
    "DiagonalPutSpread",
    # Volatility (2.22-2.35)
    "LongStraddle",
    "LongStrangle",
    "LongGuts",
    "ShortStraddle",
    "ShortStrangle",
    "ShortGuts",
    "LongCallSyntheticStraddle",
    "LongPutSyntheticStraddle",
    "ShortCallSyntheticStraddle",
    "ShortPutSyntheticStraddle",
    "CoveredShortStraddle",
    "CoveredShortStrangle",
    "Strap",
    "Strip",
    # Ratio spreads (2.36-2.39)
    "CallRatioBackspread",
    "PutRatioBackspread",
    "RatioCallSpread",
    "RatioPutSpread",
    # Butterfly (2.40-2.45)
    "LongCallButterfly",
    "ModifiedCallButterfly",
    "LongPutButterfly",
    "ModifiedPutButterfly",
    "ShortCallButterfly",
    "ShortPutButterfly",
    "LongIronButterfly",
    "ShortIronButterfly",
    # Condor (2.46-2.51)
    "LongCallCondor",
    "LongPutCondor",
    "ShortCallCondor",
    "ShortPutCondor",
    "LongIronCondor",
    "ShortIronCondor",
    # Box (2.52)
    "LongBox",
    # Collar / Seagull (2.53-2.57)
    "Collar",
    "BullishShortSeagull",
    "BearishLongSeagull",
    "BearishShortSeagull",
    "BullishLongSeagull",
]

"""Global Macro Inflation Hedge strategy (Section 19.3).

Allocate to inflation-sensitive assets (TIPS, commodities, real estate ETFs,
gold) based on inflation expectations.  When inflation expectations are
rising, increase allocation to inflation hedges; when declining, reduce.

Inflation expectations can be measured by:
- Breakeven inflation rate (TIPS yield - Treasury yield).
- CPI momentum (rate of change in CPI).
- Survey-based expectations (e.g., Michigan consumer survey).
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.market_data import InflationData
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class MacroInflationHedgeStrategyConfig(Config):
    symbols: list[str]
    asset_categories: dict[str, str] = {}
    breakeven_threshold: float = 0.025
    cpi_momentum_threshold: float = 0.002
    max_tilt: float = 1.5


class MacroInflationHedgeStrategy(Strategy[MacroInflationHedgeStrategyConfig]):
    """Global Macro Inflation Hedge (Section 19.3).

    The strategy dynamically allocates across inflation-sensitive assets
    based on the level and trend of inflation expectations.

    Asset categories:
    - TIPS (Treasury Inflation-Protected Securities).
    - Commodities (broad commodity ETFs or specific: gold, oil).
    - Real estate (REITs / real estate ETFs).
    - Equity inflation hedges (energy, materials sectors).

    Allocation logic:
    - Base allocation: equal-weight across inflation hedges.
    - Tilt: when breakeven inflation rises above threshold, overweight
      commodities and TIPS; when it falls, underweight.

    Data expectations:
        kwargs["inflation_data"]: dict with keys:
            "breakeven_rate" (float): current breakeven inflation rate.
            "breakeven_change" (float): change over last N months.
            "cpi_yoy" (float): year-over-year CPI.
            "cpi_momentum" (float): CPI change over recent period.

    Parameters
    ----------
    symbols : list[str]
        Inflation-sensitive asset symbols.
    asset_categories : dict[str, str]
        Maps symbol to category: "tips", "commodity", "real_estate", "equity".
    breakeven_threshold : float
        Breakeven rate above which to increase allocation (default 0.025 = 2.5%).
    cpi_momentum_threshold : float
        CPI momentum above which inflation is accelerating (default 0.002).
    base_weight : float
        Default weight per asset (default equal).
    max_tilt : float
        Maximum overweight/underweight tilt factor (default 1.5).
    """

    name: str = "Macro Inflation Hedge (19.3)"
    asset_classes: list[AssetClass] = [
        AssetClass.BOND,
        AssetClass.COMMODITY,
        AssetClass.ETF,
    ]

    def _compute_inflation_score(self, inflation_data: InflationData) -> float:
        """Compute an inflation regime score from -1 (deflationary) to +1 (inflationary)."""
        components: list[float] = []

        if inflation_data.breakeven_rate is not None:
            # Normalize around 2% target
            components.append((inflation_data.breakeven_rate - 0.02) / 0.02)

        if inflation_data.breakeven_change is not None:
            components.append(inflation_data.breakeven_change / 0.005)

        if inflation_data.cpi_yoy is not None:
            components.append((inflation_data.cpi_yoy - 0.02) / 0.03)

        if inflation_data.cpi_momentum is not None:
            components.append(inflation_data.cpi_momentum / 0.005)

        if not components:
            return 0.0

        return float(np.clip(np.mean(components), -1.0, 1.0))

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        inflation_data: InflationData | None = kwargs.get("inflation_data")

        # Compute inflation score
        if inflation_data:
            inflation_score = self._compute_inflation_score(inflation_data)
        else:
            # Fallback: estimate from price momentum of inflation-sensitive assets
            rets: list[float] = []
            for symbol in self.config.symbols:
                df = data.get(symbol)
                if df is not None and len(df) >= 63:
                    ret = df["Close"].iloc[-1] / df["Close"].iloc[-63] - 1.0
                    rets.append(float(ret))
            inflation_score = float(np.mean(rets)) * 10 if rets else 0.0
            inflation_score = float(np.clip(inflation_score, -1.0, 1.0))

        # Category tilts based on inflation score
        category_tilts = {
            "tips": 1.0 + 0.5 * inflation_score,
            "commodity": 1.0 + 0.8 * inflation_score,
            "real_estate": 1.0 + 0.3 * inflation_score,
            "equity": 1.0 + 0.2 * inflation_score,
            "gold": 1.0 + 0.6 * inflation_score,
        }

        # Compute weights
        raw_weights: dict[str, float] = {}
        for symbol in self.config.symbols:
            category = self.config.asset_categories.get(symbol, "commodity")
            tilt = category_tilts.get(category, 1.0)
            tilt = float(
                np.clip(tilt, 1.0 / self.config.max_tilt, self.config.max_tilt)
            )
            raw_weights[symbol] = tilt

        # Normalize to sum to 1
        total = sum(raw_weights.values())
        if total <= 0:
            return signals

        for symbol, raw_w in raw_weights.items():
            symbol = str(symbol)
            weight = raw_w / total

            # Signal direction based on inflation score
            if inflation_score > 0:
                signal_type = SignalType.LONG
                strength = float(min(abs(inflation_score), 1.0))
            elif inflation_score < -0.5:
                # Strong deflationary signal: reduce inflation hedges
                signal_type = SignalType.SHORT
                strength = float(min(abs(inflation_score), 1.0))
            else:
                # Mild deflation or neutral: small long position
                signal_type = SignalType.LONG
                strength = 0.3

            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=signal_type,
                    strength=strength,
                    target_weight=weight
                    if signal_type == SignalType.LONG
                    else -weight * 0.5,
                    metadata={
                        "strategy": "inflation_hedge",
                        "inflation_score": float(inflation_score),
                        "category": self.config.asset_categories.get(symbol, "unknown"),
                        "raw_tilt": float(raw_weights[symbol]),
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=252,
            extra={"inflation_data": True},
        )

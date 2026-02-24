"""Bond Immunization strategy (Section 5.5).

Match portfolio duration (and optionally convexity) to a future liability
or obligation maturity.  By matching duration, the portfolio is immunized
against parallel shifts in the yield curve.  Using 2-3 bonds allows matching
both duration and convexity for protection against non-parallel shifts.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.market_data import BondInfo
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class BondImmunizationStrategyConfig(Config):
    symbols: list[str]
    target_duration: float = 5.0
    target_convexity: float | None = None
    rebalance_threshold: float = 0.1


class BondImmunizationStrategy(Strategy[BondImmunizationStrategyConfig]):
    """Bond Immunization (Section 5.5).

    Given a future obligation (liability) with a known maturity, construct a
    portfolio of 2-3 bonds such that:
    1. Portfolio duration = liability duration (or investment horizon).
    2. Portfolio convexity >= liability convexity (to benefit from yield changes).
    3. PV of portfolio >= PV of liability.

    The optimization finds weights w_i such that:
        sum(w_i * D_i) = D_target   (duration match)
        sum(w_i * C_i) >= C_target  (convexity match)
        sum(w_i) = 1                (full investment)

    Bond data is passed via kwargs:
        kwargs["bond_info"]: dict[str, BondInfo] with keys
            "duration", "convexity", "yield", "price", "maturity".

    Parameters
    ----------
    symbols : list[str]
        Available bond symbols.
    target_duration : float
        Duration of the liability / investment horizon (default 5.0).
    target_convexity : float | None
        Minimum convexity target (default None = no convexity constraint).
    rebalance_threshold : float
        Rebalance when duration mismatch exceeds this (default 0.1 years).
    """

    name: str = "Bond Immunization (5.5)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def _solve_duration_match(
        self,
        durations: list[float],
        convexities: list[float],
        target_dur: float,
        target_conv: float | None,
    ) -> list[float] | None:
        """Solve for portfolio weights that match target duration.

        For 2 bonds: exact analytical solution.
        For 3+ bonds: use least-squares with constraints.
        """
        n = len(durations)
        if n < 2:
            return None

        d = np.array(durations)

        if n == 2:
            # Analytical: w1*D1 + w2*D2 = D_target, w1 + w2 = 1
            if abs(d[1] - d[0]) < 1e-10:
                return None
            w1 = (target_dur - d[1]) / (d[0] - d[1])
            w2 = 1.0 - w1
            if w1 < -0.1 or w2 < -0.1:
                return None
            return [float(np.clip(w1, 0, 1)), float(np.clip(w2, 0, 1))]

        # For 3+ bonds, use optimization
        try:
            from scipy.optimize import minimize

            def objective(w: np.ndarray) -> float:
                # Minimize deviation from equal weights (diversification)
                return float(np.sum((w - 1.0 / n) ** 2))

            constraints = [
                {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
                {"type": "eq", "fun": lambda w: np.dot(w, d) - target_dur},
            ]

            if target_conv is not None:
                c = np.array(convexities)
                constraints.append(
                    {"type": "ineq", "fun": lambda w: np.dot(w, c) - target_conv}
                )

            bounds = [(0.0, 1.0)] * n
            w0 = np.ones(n) / n

            result = minimize(
                objective, w0, method="SLSQP", bounds=bounds, constraints=constraints
            )
            if result.success:
                return [float(x) for x in result.x]
        except ImportError:
            pass

        # Fallback: simple proportional allocation to bracket the target
        # Find two bonds that bracket the target duration
        sorted_idx = np.argsort(d)
        below = [i for i in sorted_idx if d[i] <= target_dur]
        above = [i for i in sorted_idx if d[i] > target_dur]

        if below and above:
            i_low = below[-1]  # highest duration below target
            i_high = above[0]  # lowest duration above target
            if abs(d[i_high] - d[i_low]) < 1e-10:
                return None
            w_low = (d[i_high] - target_dur) / (d[i_high] - d[i_low])
            weights = [0.0] * n
            weights[i_low] = float(w_low)
            weights[i_high] = float(1.0 - w_low)
            return weights

        return None

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        if not bond_info:
            return signals

        # Gather duration and convexity data
        valid_symbols: list[str] = []
        durations: list[float] = []
        convexities: list[float] = []

        for symbol in self.config.symbols:
            info = bond_info.get(symbol, BondInfo())
            if not info.duration:
                continue
            valid_symbols.append(symbol)
            durations.append(info.duration)
            convexities.append(info.convexity)

        if len(valid_symbols) < 2:
            return signals

        weights = self._solve_duration_match(
            durations,
            convexities,
            self.config.target_duration,
            self.config.target_convexity,
        )

        if weights is None:
            return signals

        # Compute achieved duration for metadata
        achieved_duration = sum(w * d for w, d in zip(weights, durations))
        achieved_convexity = sum(w * c for w, c in zip(weights, convexities))

        for i, symbol in enumerate(valid_symbols):
            if weights[i] < 0.01:
                continue

            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=0.8,
                    target_weight=weights[i],
                    metadata={
                        "strategy": "immunization",
                        "bond_duration": float(durations[i]),
                        "bond_convexity": float(convexities[i]),
                        "portfolio_duration": float(achieved_duration),
                        "portfolio_convexity": float(achieved_convexity),
                        "target_duration": float(self.config.target_duration),
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"bond_info": True},
        )

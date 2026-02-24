"""Fixed Income Butterfly strategies (Sections 5.6-5.8.1).

Butterfly trades involve three maturities: short (T1), medium (T2), long (T3).
The "body" is the medium maturity and the "wings" are short and long.

Implements:
- DollarDurationNeutralButterfly (5.6): Long wings, short body, dollar-duration
  neutral so that parallel shifts have zero P&L impact.
- FiftyFiftyButterfly (5.7): Equal dollar-duration in each wing.
- RegressionWeightedButterfly (5.8): Weight wings by historical regression beta.
- MaturityWeightedButterfly (5.8.1): beta = (T2-T1)/(T3-T2).
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import computed_field

from algotrading.core.base_config import Config
from algotrading.core.market_data import BondInfo
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class DollarDurationNeutralButterflyConfig(Config):
    short_wing: str
    body: str
    long_wing: str

    @computed_field
    @property
    def symbols(self) -> list[str]:
        return [self.short_wing, self.body, self.long_wing]


class DollarDurationNeutralButterfly(Strategy[DollarDurationNeutralButterflyConfig]):
    """Dollar-Duration-Neutral Butterfly (Section 5.6).

    Long barbell (short + long maturity bonds), short bullet (medium maturity).
    Weights are chosen so the total dollar duration of the position is zero:

        w1 * DD1 + w2 * DD2 + w3 * DD3 = 0
        w1 + w3 = -w2  (wings offset body)

    where DD_i = Price_i * Duration_i / 100.

    This trade profits from yield curve curvature changes (the "butterfly
    spread" = 2*y2 - y1 - y3).

    Parameters
    ----------
    symbols : list[str]
        Three bond symbols [short_wing, body, long_wing].
    short_wing : str
        Symbol for the short-maturity bond.
    body : str
        Symbol for the medium-maturity bond.
    long_wing : str
        Symbol for the long-maturity bond.
    """

    name: str = "Dollar-Duration-Neutral Butterfly (5.6)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def _compute_weights(
        self, dd_short: float, dd_body: float, dd_long: float
    ) -> tuple[float, float, float] | None:
        """Compute dollar-duration-neutral weights.

        Short 1 unit of the body.  Solve:
            w_short * DD_short + w_long * DD_long = DD_body  (neutralize body)
            w_short + w_long = 1  (normalize wings)

        Returns (w_short, w_body, w_long) where w_body = -1.
        """
        if abs(dd_long - dd_short) < 1e-10:
            return None

        w_long = (dd_body - dd_short) / (dd_long - dd_short)
        w_short = 1.0 - w_long

        if w_short < 0 or w_long < 0:
            return None

        return (w_short, -1.0, w_long)

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        if not bond_info:
            return signals

        short_info = bond_info.get(self.config.short_wing, BondInfo())
        body_info = bond_info.get(self.config.body, BondInfo())
        long_info = bond_info.get(self.config.long_wing, BondInfo())

        # Dollar duration = price * duration / 100
        dd_short = short_info.price * short_info.duration / 100
        dd_body = body_info.price * body_info.duration / 100
        dd_long = long_info.price * long_info.duration / 100

        if dd_short == 0 or dd_body == 0 or dd_long == 0:
            return signals

        weights = self._compute_weights(dd_short, dd_body, dd_long)
        if weights is None:
            return signals

        w_short, w_body, w_long = weights

        # Butterfly spread = 2*y_body - y_short - y_long
        y_short = short_info.yield_
        y_body = body_info.yield_
        y_long = long_info.yield_
        butterfly_spread = 2 * y_body - y_short - y_long

        legs = [
            SignalLeg(
                symbol=self.config.short_wing,
                signal_type=SignalType.LONG,
                ratio=abs(w_short),
                metadata={"role": "short_wing"},
            ),
            SignalLeg(
                symbol=self.config.body,
                signal_type=SignalType.SHORT,
                ratio=1.0,
                metadata={"role": "body"},
            ),
            SignalLeg(
                symbol=self.config.long_wing,
                signal_type=SignalType.LONG,
                ratio=abs(w_long),
                metadata={"role": "long_wing"},
            ),
        ]

        signals.append(
            Signal(
                timestamp=now,
                symbol=self.config.body,
                signal_type=SignalType.SHORT,
                strength=0.7,
                legs=legs,
                metadata={
                    "strategy": "dd_neutral_butterfly",
                    "w_short": float(w_short),
                    "w_body": float(w_body),
                    "w_long": float(w_long),
                    "butterfly_spread": float(butterfly_spread),
                    "dd_short": float(dd_short),
                    "dd_body": float(dd_body),
                    "dd_long": float(dd_long),
                },
            )
        )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.short_wing, self.config.body, self.config.long_wing],
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"bond_info": True},
        )


class FiftyFiftyButterflyConfig(Config):
    short_wing: str
    body: str
    long_wing: str

    @computed_field
    @property
    def symbols(self) -> list[str]:
        return [self.short_wing, self.body, self.long_wing]


class FiftyFiftyButterfly(Strategy[FiftyFiftyButterflyConfig]):
    """Fifty-Fifty Butterfly (Section 5.7).

    Equal dollar-duration in each wing.  Each wing contributes 50% of the
    total dollar duration needed to offset the body.

    Parameters
    ----------
    symbols : list[str]
        [short_wing, body, long_wing].
    """

    name: str = "Fifty-Fifty Butterfly (5.7)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        if not bond_info:
            return signals

        short_info = bond_info.get(self.config.short_wing, BondInfo())
        body_info = bond_info.get(self.config.body, BondInfo())
        long_info = bond_info.get(self.config.long_wing, BondInfo())

        dd_short = short_info.price * short_info.duration / 100
        dd_body = body_info.price * body_info.duration / 100
        dd_long = long_info.price * long_info.duration / 100

        if dd_short <= 0 or dd_body <= 0 or dd_long <= 0:
            return signals

        # Each wing contributes 50% of body DD
        w_short = (0.5 * dd_body) / dd_short
        w_long = (0.5 * dd_body) / dd_long

        legs = [
            SignalLeg(
                symbol=self.config.short_wing,
                signal_type=SignalType.LONG,
                ratio=abs(w_short),
                metadata={"role": "short_wing"},
            ),
            SignalLeg(
                symbol=self.config.body,
                signal_type=SignalType.SHORT,
                ratio=1.0,
                metadata={"role": "body"},
            ),
            SignalLeg(
                symbol=self.config.long_wing,
                signal_type=SignalType.LONG,
                ratio=abs(w_long),
                metadata={"role": "long_wing"},
            ),
        ]

        signals.append(
            Signal(
                timestamp=now,
                symbol=self.config.body,
                signal_type=SignalType.SHORT,
                strength=0.7,
                legs=legs,
                metadata={
                    "strategy": "fifty_fifty_butterfly",
                    "w_short": float(w_short),
                    "w_long": float(w_long),
                },
            )
        )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.short_wing, self.config.body, self.config.long_wing],
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"bond_info": True},
        )


class RegressionWeightedButterflyConfig(Config):
    short_wing: str
    body: str
    long_wing: str
    regression_window: int = 252

    @computed_field
    @property
    def symbols(self) -> list[str]:
        return [self.short_wing, self.body, self.long_wing]


class RegressionWeightedButterfly(Strategy[RegressionWeightedButterflyConfig]):
    """Regression-Weighted Butterfly (Section 5.8).

    Weight the wings using a historical regression coefficient beta.
    Regress changes in the body yield on changes in the wing yields:

        dY_body = alpha + beta_short * dY_short + beta_long * dY_long + eps

    Use the regression betas to weight the wings for better hedging of
    non-parallel shifts.

    Parameters
    ----------
    symbols : list[str]
        [short_wing, body, long_wing].
    regression_window : int
        Lookback for regression (default 252).
    """

    name: str = "Regression-Weighted Butterfly (5.8)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def _compute_regression_betas(
        self, data: dict[str, pd.DataFrame]
    ) -> tuple[float, float] | None:
        """Regress body yield changes on wing yield changes."""
        short_df = data.get(self.config.short_wing)
        body_df = data.get(self.config.body)
        long_df = data.get(self.config.long_wing)

        if short_df is None or body_df is None or long_df is None:
            return None

        min_len = min(len(short_df), len(body_df), len(long_df))
        if min_len < self.config.regression_window:
            return None

        # Use Close prices (bond prices proxy for yields in inverse)
        dy_short = (
            short_df["Close"]
            .pct_change()
            .iloc[-self.config.regression_window :]
            .dropna()
        )
        dy_body = (
            body_df["Close"]
            .pct_change()
            .iloc[-self.config.regression_window :]
            .dropna()
        )
        dy_long = (
            long_df["Close"]
            .pct_change()
            .iloc[-self.config.regression_window :]
            .dropna()
        )

        # Align
        common = dy_short.index.intersection(dy_body.index).intersection(dy_long.index)
        if len(common) < 30:
            return None

        X = np.column_stack(
            [
                dy_short.loc[common].values,
                dy_long.loc[common].values,
            ]
        )
        y = dy_body.loc[common].values

        # OLS: beta = (X'X)^-1 X'y
        try:
            XtX = X.T @ X
            Xty = X.T @ y
            betas = np.linalg.solve(XtX, Xty)
            return (float(betas[0]), float(betas[1]))
        except np.linalg.LinAlgError:
            return None

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        if not bond_info:
            return signals

        betas = self._compute_regression_betas(data)
        if betas is None:
            return signals

        beta_short, beta_long = betas

        short_info = bond_info.get(self.config.short_wing, BondInfo())
        body_info = bond_info.get(self.config.body, BondInfo())
        long_info = bond_info.get(self.config.long_wing, BondInfo())

        dd_short = short_info.price * short_info.duration / 100
        dd_body = body_info.price * body_info.duration / 100
        dd_long = long_info.price * long_info.duration / 100

        if dd_short <= 0 or dd_body <= 0 or dd_long <= 0:
            return signals

        # Weight wings by regression betas
        total_beta = abs(beta_short) + abs(beta_long)
        if total_beta < 1e-10:
            return signals

        w_short_pct = abs(beta_short) / total_beta
        w_long_pct = abs(beta_long) / total_beta

        w_short = (w_short_pct * dd_body) / dd_short
        w_long = (w_long_pct * dd_body) / dd_long

        legs = [
            SignalLeg(
                symbol=self.config.short_wing,
                signal_type=SignalType.LONG,
                ratio=abs(w_short),
                metadata={"role": "short_wing"},
            ),
            SignalLeg(
                symbol=self.config.body,
                signal_type=SignalType.SHORT,
                ratio=1.0,
                metadata={"role": "body"},
            ),
            SignalLeg(
                symbol=self.config.long_wing,
                signal_type=SignalType.LONG,
                ratio=abs(w_long),
                metadata={"role": "long_wing"},
            ),
        ]

        signals.append(
            Signal(
                timestamp=now,
                symbol=self.config.body,
                signal_type=SignalType.SHORT,
                strength=0.7,
                legs=legs,
                metadata={
                    "strategy": "regression_weighted_butterfly",
                    "beta_short": float(beta_short),
                    "beta_long": float(beta_long),
                    "w_short": float(w_short),
                    "w_long": float(w_long),
                },
            )
        )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.short_wing, self.config.body, self.config.long_wing],
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.regression_window + 10,
            extra={"bond_info": True},
        )


class MaturityWeightedButterflyConfig(Config):
    short_wing: str
    body: str
    long_wing: str

    @computed_field
    @property
    def symbols(self) -> list[str]:
        return [self.short_wing, self.body, self.long_wing]


class MaturityWeightedButterfly(Strategy[MaturityWeightedButterflyConfig]):
    """Maturity-Weighted Butterfly (Section 5.8.1).

    A special case of the regression-weighted butterfly where the regression
    beta is approximated by the maturity ratio:

        beta = (T2 - T1) / (T3 - T2)

    where T1, T2, T3 are the maturities of the short wing, body, and long wing.

    Parameters
    ----------
    symbols : list[str]
        [short_wing, body, long_wing].
    """

    name: str = "Maturity-Weighted Butterfly (5.8.1)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        if not bond_info:
            return signals

        short_info = bond_info.get(self.config.short_wing, BondInfo())
        body_info = bond_info.get(self.config.body, BondInfo())
        long_info = bond_info.get(self.config.long_wing, BondInfo())

        t1 = short_info.maturity
        t2 = body_info.maturity
        t3 = long_info.maturity

        if t3 <= t2 or t2 <= t1:
            return signals

        beta = (t2 - t1) / (t3 - t2)

        dd_short = short_info.price * short_info.duration / 100
        dd_body = body_info.price * body_info.duration / 100
        dd_long = long_info.price * long_info.duration / 100

        if dd_short <= 0 or dd_body <= 0 or dd_long <= 0:
            return signals

        # Weight short wing by beta/(1+beta), long wing by 1/(1+beta)
        w_short_pct = beta / (1.0 + beta)
        w_long_pct = 1.0 / (1.0 + beta)

        w_short = (w_short_pct * dd_body) / dd_short
        w_long = (w_long_pct * dd_body) / dd_long

        legs = [
            SignalLeg(
                symbol=self.config.short_wing,
                signal_type=SignalType.LONG,
                ratio=abs(w_short),
                metadata={"role": "short_wing"},
            ),
            SignalLeg(
                symbol=self.config.body,
                signal_type=SignalType.SHORT,
                ratio=1.0,
                metadata={"role": "body"},
            ),
            SignalLeg(
                symbol=self.config.long_wing,
                signal_type=SignalType.LONG,
                ratio=abs(w_long),
                metadata={"role": "long_wing"},
            ),
        ]

        signals.append(
            Signal(
                timestamp=now,
                symbol=self.config.body,
                signal_type=SignalType.SHORT,
                strength=0.7,
                legs=legs,
                metadata={
                    "strategy": "maturity_weighted_butterfly",
                    "beta": float(beta),
                    "t1": float(t1),
                    "t2": float(t2),
                    "t3": float(t3),
                    "w_short": float(w_short),
                    "w_long": float(w_long),
                },
            )
        )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.short_wing, self.config.body, self.config.long_wing],
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"bond_info": True},
        )

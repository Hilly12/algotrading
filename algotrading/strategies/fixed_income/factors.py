"""Fixed Income Factor strategies (Sections 5.9-5.11).

Implements cross-sectional factor strategies applied to corporate bonds:
- LowRiskFactorStrategy (5.9): Long low-risk bonds, short high-risk bonds.
- ValueFactorStrategy (5.10): Compare observed credit spread to theoretical,
  long undervalued (wide spread), short overvalued (tight spread).
- CarryFactorStrategy (5.11): Rank bonds by carry = yield + roll-down return,
  long the top portfolio, short the bottom.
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


class LowRiskFactorStrategyConfig(Config):
    symbols: list[str]
    risk_weights: dict[str, float] = {"rating": 0.4, "duration": 0.3, "volatility": 0.3}
    long_pct: float = 0.8
    short_pct: float = 0.2
    vol_window: int = 60


class LowRiskFactorStrategy(Strategy[LowRiskFactorStrategyConfig]):
    """Low-Risk Factor (Section 5.9).

    Rank bonds by a composite risk score (inverse of rating + short maturity +
    low volatility).  Long the lowest-risk quintile, short the highest-risk
    quintile.

    The risk score combines:
    - Credit rating (numeric: AAA=1, AA=2, ..., CCC=7).
    - Duration (shorter = lower risk).
    - Return volatility over a trailing window.

    Parameters
    ----------
    symbols : list[str]
        Bond identifiers.
    risk_weights : dict[str, float]
        Weights for risk components (default equal).
    long_pct / short_pct : float
        Percentile thresholds.
    vol_window : int
        Window for return volatility (default 60).
    """

    name: str = "Low-Risk Factor (5.9)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    # Numeric rating map (lower = safer)
    RATING_MAP: dict[str, float] = {
        "AAA": 1.0,
        "AA+": 1.5,
        "AA": 2.0,
        "AA-": 2.5,
        "A+": 3.0,
        "A": 3.5,
        "A-": 4.0,
        "BBB+": 4.5,
        "BBB": 5.0,
        "BBB-": 5.5,
        "BB+": 6.0,
        "BB": 6.5,
        "BB-": 7.0,
        "B+": 7.5,
        "B": 8.0,
        "B-": 8.5,
        "CCC": 9.0,
        "CC": 9.5,
        "C": 10.0,
        "D": 10.0,
    }

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        if not bond_info:
            return signals

        risk_scores: dict[str, float] = {}

        for symbol in self.config.symbols:
            info = bond_info.get(symbol, BondInfo())
            rating = info.rating
            if not info.duration:
                continue

            # Rating component (higher = riskier)
            rating_score = self.RATING_MAP.get(str(rating).upper(), 5.0)

            # Volatility component
            vol_score = 0.5  # default
            df = data.get(symbol)
            if df is not None and len(df) >= self.config.vol_window:
                rets = df["Close"].pct_change().iloc[-self.config.vol_window :]
                vol_score = float(rets.std()) * np.sqrt(252)

            # Composite risk (higher = riskier)
            w = self.config.risk_weights
            risk = (
                w.get("rating", 0.33) * (rating_score / 10.0)
                + w.get("duration", 0.33) * (info.duration / 30.0)
                + w.get("volatility", 0.33) * min(vol_score / 0.20, 1.0)
            )
            risk_scores[symbol] = risk

        if len(risk_scores) < 3:
            return signals

        scores = pd.Series(risk_scores)
        # For low-risk factor: low risk = high rank (we want to long low-risk)
        inv_ranks = (1.0 - scores).rank(pct=True)

        n_long = int((inv_ranks >= self.config.long_pct).sum())
        n_short = int((inv_ranks <= self.config.short_pct).sum())

        for symbol, pct_rank in inv_ranks.items():
            symbol = str(symbol)
            if pct_rank >= self.config.long_pct:
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                weight = 1.0 / max(n_long, 1)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "strategy": "low_risk_factor",
                            "risk_score": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )
            elif pct_rank <= self.config.short_pct:
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                weight = -1.0 / max(n_short, 1)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "strategy": "low_risk_factor",
                            "risk_score": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.vol_window + 10,
            extra={"bond_info": True},
        )


class ValueFactorStrategyConfig(Config):
    symbols: list[str]
    long_pct: float = 0.8
    short_pct: float = 0.2


class ValueFactorStrategy(Strategy[ValueFactorStrategyConfig]):
    """Value Factor for Bonds (Section 5.10).

    Compare the observed credit spread of each bond to a "theoretical" spread
    estimated via cross-sectional regression on bond characteristics (rating,
    duration, sector).  Bonds with spreads wider than predicted are "cheap"
    (undervalued), tighter are "rich" (overvalued).

    Regression model:
        Spread_i = a + b1*Rating_i + b2*Duration_i + b3*Sector_i + eps_i

    Residual > 0 => bond is cheap (wide spread vs. model) => LONG
    Residual < 0 => bond is rich (tight spread vs. model) => SHORT

    Parameters
    ----------
    symbols : list[str]
        Bond identifiers.
    long_pct / short_pct : float
        Percentile thresholds for long/short (default 0.8/0.2).
    """

    name: str = "Value Factor (5.10)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    RATING_MAP: dict[str, float] = LowRiskFactorStrategy.RATING_MAP

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        if not bond_info:
            return signals

        # Build cross-sectional data
        rows: list[dict] = []
        for symbol in self.config.symbols:
            info = bond_info.get(symbol, BondInfo())
            spread = info.spread or info.credit_spread
            duration = info.duration
            rating = info.rating

            if spread is None or not duration:
                continue

            rows.append(
                {
                    "symbol": symbol,
                    "spread": spread,
                    "duration": duration,
                    "rating_num": self.RATING_MAP.get(str(rating).upper(), 5.0),
                }
            )

        if len(rows) < 5:
            return signals

        df_cross = pd.DataFrame(rows).set_index("symbol")

        # Cross-sectional regression: spread ~ rating + duration
        X = df_cross[["rating_num", "duration"]].values
        X = np.column_stack([np.ones(len(X)), X])  # add intercept
        y = df_cross["spread"].values

        try:
            betas = np.linalg.lstsq(X, y, rcond=None)[0]
            predicted = X @ betas
            residuals = y - predicted
        except np.linalg.LinAlgError:
            return signals

        df_cross["residual"] = residuals
        ranks = df_cross["residual"].rank(pct=True)

        n_long = int((ranks >= self.config.long_pct).sum())
        n_short = int((ranks <= self.config.short_pct).sum())

        for symbol in df_cross.index:
            symbol = str(symbol)
            pct_rank = ranks[symbol]
            if pct_rank >= self.config.long_pct:
                # Cheap bond (wide spread vs. model)
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                weight = 1.0 / max(n_long, 1)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "strategy": "value_factor",
                            "spread": float(df_cross.loc[symbol, "spread"]),
                            "residual": float(df_cross.loc[symbol, "residual"]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )
            elif pct_rank <= self.config.short_pct:
                # Rich bond (tight spread vs. model)
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                weight = -1.0 / max(n_short, 1)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "strategy": "value_factor",
                            "spread": float(df_cross.loc[symbol, "spread"]),
                            "residual": float(df_cross.loc[symbol, "residual"]),
                            "percentile_rank": float(pct_rank),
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


class CarryFactorStrategyConfig(Config):
    symbols: list[str]
    rolldown_horizon: float = 1.0
    long_pct: float = 0.8
    short_pct: float = 0.2


class CarryFactorStrategy(Strategy[CarryFactorStrategyConfig]):
    """Carry Factor for Bonds (Section 5.11).

    Rank bonds by carry = yield + roll-down return.

    Roll-down return estimates the price appreciation from "rolling down" the
    yield curve as time passes (assuming the curve stays constant):
        Roll-down = -(Duration * dY_rolldown)
    where dY_rolldown = Y(T - dt) - Y(T) from the current curve.

    Parameters
    ----------
    symbols : list[str]
        Bond identifiers.
    rolldown_horizon : float
        Horizon for roll-down calculation in years (default 1.0).
    long_pct / short_pct : float
        Percentile thresholds.
    """

    name: str = "Carry Factor (5.11)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        yield_curve: dict[float, float] | None = kwargs.get("yield_curve")

        if not bond_info:
            return signals

        carry_scores: dict[str, float] = {}

        for symbol in self.config.symbols:
            info = bond_info.get(symbol, BondInfo())
            ytm = info.yield_
            duration = info.duration
            maturity = info.maturity

            if not ytm or not duration:
                continue

            # Compute roll-down return
            rolldown_return = 0.0
            if yield_curve is not None and maturity:
                # Find yield at (maturity - rolldown_horizon) on the curve
                target_maturity = maturity - self.config.rolldown_horizon
                if target_maturity > 0:
                    # Interpolate yield curve
                    maturities = sorted(yield_curve.keys())
                    yields = [yield_curve[m] for m in maturities]
                    if len(maturities) >= 2:
                        y_current = np.interp(maturity, maturities, yields)
                        y_rolled = np.interp(target_maturity, maturities, yields)
                        dy_rolldown = y_rolled - y_current
                        rolldown_return = -duration * dy_rolldown

            carry = ytm + rolldown_return
            carry_scores[symbol] = carry

        if len(carry_scores) < 3:
            return signals

        scores = pd.Series(carry_scores)
        ranks = scores.rank(pct=True)

        n_long = int((ranks >= self.config.long_pct).sum())
        n_short = int((ranks <= self.config.short_pct).sum())

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            if pct_rank >= self.config.long_pct:
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                weight = 1.0 / max(n_long, 1)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "strategy": "carry_factor",
                            "carry": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )
            elif pct_rank <= self.config.short_pct:
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                weight = -1.0 / max(n_short, 1)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "strategy": "carry_factor",
                            "carry": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"bond_info": True, "yield_curve": True},
        )

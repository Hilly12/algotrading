"""Convertible Bond Arbitrage strategies (Sections 12.1-12.2).

Implements:
- ConvertibleArbStrategy (12.1): Long the convertible bond, short delta
  shares of the underlying stock.  Profits from the convertible's embedded
  optionality (gamma) and credit carry.
- ConvertibleOASStrategy (12.2): Trade based on the option-adjusted spread
  of the convertible relative to theoretical fair value.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class ConvertibleArbStrategy(Strategy):
    """Convertible Bond Arbitrage (Section 12.1).

    Classic delta-neutral convertible arbitrage:
    1. Long the convertible bond.
    2. Short delta shares of the underlying stock.

    The trade profits from:
    - Gamma: the convertible's delta changes with stock price, generating
      P&L from rebalancing the hedge.
    - Carry: the convertible pays coupons; the short stock generates rebate.
    - Credit: if the credit improves, the bond appreciates.

    Data expectations:
        kwargs["convertible_data"]: dict[str, dict] with keys:
            "delta" (float): convertible's equity delta.
            "conversion_ratio" (float): shares per bond.
            "bond_price" (float): convertible bond price.
            "parity" (float): conversion value = stock_price * conversion_ratio.
            "premium" (float): (bond_price - parity) / parity.
            "coupon" (float): annual coupon rate.
            "credit_spread" (float): credit spread in bps.

    Parameters
    ----------
    symbols : list[str]
        Convertible bond symbols.
    max_premium : float
        Maximum conversion premium to enter (default 0.30 = 30%).
    min_premium : float
        Minimum premium (bonds too deep in the money are like stock) (default 0.05).
    rehedge_threshold : float
        Delta change threshold to rehedge (default 0.05).
    """

    name: str = "Convertible Arbitrage (12.1)"
    asset_classes: list[AssetClass] = [AssetClass.CONVERTIBLE, AssetClass.STOCK]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "max_premium": 0.30,
            "min_premium": 0.05,
            "rehedge_threshold": 0.05,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        convertible_data: dict[str, dict] | None = kwargs.get("convertible_data")
        if not convertible_data:
            return signals

        for symbol in self.symbols:
            info = convertible_data.get(symbol, {})
            delta = info.get("delta")
            conversion_ratio = info.get("conversion_ratio", 0)
            bond_price = info.get("bond_price")
            premium = info.get("premium")
            underlying = info.get("underlying", symbol.replace("_CB", ""))

            if delta is None or bond_price is None or premium is None:
                continue

            # Filter: only trade bonds in the "sweet spot" of premium
            if premium < self.min_premium or premium > self.max_premium:
                continue

            # Hedge ratio: short delta * conversion_ratio shares per bond
            hedge_shares = abs(delta) * conversion_ratio

            # Strength: inversely proportional to premium (lower premium = stronger)
            strength = float(1.0 - (premium - self.min_premium) / (self.max_premium - self.min_premium))
            strength = max(min(strength, 1.0), 0.3)

            legs = [
                SignalLeg(
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    ratio=1.0,
                    metadata={
                        "role": "long_convertible",
                        "bond_price": float(bond_price),
                    },
                ),
                SignalLeg(
                    symbol=underlying,
                    signal_type=SignalType.SHORT,
                    ratio=hedge_shares,
                    metadata={
                        "role": "delta_hedge",
                        "delta": float(delta),
                        "conversion_ratio": float(conversion_ratio),
                    },
                ),
            ]

            signals.append(Signal(
                timestamp=now,
                symbol=symbol,
                signal_type=SignalType.LONG,
                strength=strength,
                legs=legs,
                metadata={
                    "strategy": "convertible_arb",
                    "delta": float(delta),
                    "premium": float(premium),
                    "bond_price": float(bond_price),
                    "hedge_shares": float(hedge_shares),
                    "underlying": underlying,
                    "coupon": float(info.get("coupon", 0)),
                },
            ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            extra={"convertible_data": True},
        )


class ConvertibleOASStrategy(Strategy):
    """Convertible OAS Trading (Section 12.2).

    Evaluate convertible bonds by their Option-Adjusted Spread (OAS).
    The OAS represents the excess spread after accounting for the embedded
    equity option.

    - High OAS relative to theoretical value => convertible is cheap => LONG.
    - Low OAS relative to theoretical value => convertible is rich => SHORT/EXIT.

    Theoretical OAS is estimated from a cross-sectional regression on credit
    rating, equity volatility, and time to maturity.

    Parameters
    ----------
    symbols : list[str]
        Convertible bond symbols.
    oas_entry_threshold : float
        OAS residual (actual - theoretical) to enter long (default 50 bps).
    oas_exit_threshold : float
        Threshold for short/exit (default -50 bps, i.e., tight vs. fair).
    """

    name: str = "Convertible OAS (12.2)"
    asset_classes: list[AssetClass] = [AssetClass.CONVERTIBLE]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "oas_entry_threshold": 50.0,
            "oas_exit_threshold": -50.0,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        convertible_data: dict[str, dict] | None = kwargs.get("convertible_data")
        if not convertible_data:
            return signals

        # Gather data for cross-sectional regression
        rows: list[dict] = []
        for symbol in self.symbols:
            info = convertible_data.get(symbol, {})
            oas = info.get("oas")
            rating = info.get("credit_rating_num", 5.0)
            eq_vol = info.get("equity_vol", 0.3)
            maturity = info.get("maturity", 5.0)

            if oas is None:
                continue

            rows.append({
                "symbol": symbol,
                "oas": oas,
                "rating": rating,
                "eq_vol": eq_vol,
                "maturity": maturity,
            })

        if len(rows) < 5:
            # Not enough for cross-sectional regression; use absolute thresholds
            for symbol in self.symbols:
                info = convertible_data.get(symbol, {})
                oas = info.get("oas")
                theoretical_oas = info.get("theoretical_oas")

                if oas is None:
                    continue

                if theoretical_oas is not None:
                    residual = oas - theoretical_oas
                else:
                    # Simple heuristic: OAS > 200 bps is probably cheap
                    residual = oas - 200.0

                if residual > self.oas_entry_threshold:
                    strength = float(min(residual / 200.0, 1.0))
                    signals.append(Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        metadata={
                            "strategy": "convertible_oas",
                            "oas": float(oas),
                            "oas_residual": float(residual),
                        },
                    ))
                elif residual < self.oas_exit_threshold:
                    strength = float(min(abs(residual) / 200.0, 1.0))
                    signals.append(Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        metadata={
                            "strategy": "convertible_oas",
                            "oas": float(oas),
                            "oas_residual": float(residual),
                        },
                    ))
            return signals

        # Cross-sectional regression: OAS ~ rating + eq_vol + maturity
        df_cross = pd.DataFrame(rows).set_index("symbol")
        X = df_cross[["rating", "eq_vol", "maturity"]].values
        X = np.column_stack([np.ones(len(X)), X])
        y = df_cross["oas"].values

        try:
            betas = np.linalg.lstsq(X, y, rcond=None)[0]
            predicted = X @ betas
            residuals = y - predicted
        except np.linalg.LinAlgError:
            return signals

        df_cross["residual"] = residuals
        n_long = int((df_cross["residual"] > self.oas_entry_threshold).sum())
        n_short = int((df_cross["residual"] < self.oas_exit_threshold).sum())

        for i, symbol in enumerate(df_cross.index):
            residual = float(df_cross.loc[symbol, "residual"])

            if residual > self.oas_entry_threshold:
                strength = float(min(residual / 200.0, 1.0))
                weight = 1.0 / max(n_long, 1)
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    target_weight=weight,
                    metadata={
                        "strategy": "convertible_oas",
                        "oas": float(df_cross.loc[symbol, "oas"]),
                        "theoretical_oas": float(predicted[i]),
                        "oas_residual": float(residual),
                    },
                ))
            elif residual < self.oas_exit_threshold:
                strength = float(min(abs(residual) / 200.0, 1.0))
                weight = -1.0 / max(n_short, 1)
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    target_weight=weight,
                    metadata={
                        "strategy": "convertible_oas",
                        "oas": float(df_cross.loc[symbol, "oas"]),
                        "theoretical_oas": float(predicted[i]),
                        "oas_residual": float(residual),
                    },
                ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            extra={"convertible_data": True},
        )

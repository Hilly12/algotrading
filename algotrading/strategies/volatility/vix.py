"""VIX Futures Basis Trading strategy (Section 7.2).

Mean-reversion on the VIX futures basis:
    B = P_UX1 - P_VIX   (front-month VIX futures price minus VIX spot)
    D = B / T            (daily basis, where T = business days to settlement)

Short VIX futures in contango (D > threshold), long in backwardation
(D < -threshold).  The trade profits as the futures converge toward the
spot VIX at expiration.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class VIXFuturesBasisStrategy(Strategy):
    """VIX Futures Basis Trading (Section 7.2).

    Computes the daily basis D = (P_UX1 - P_VIX) / T where T is the number
    of business days to the front-month future's settlement date.

    - When D > contango_threshold: short VIX futures (contango, futures
      overpriced relative to spot, expect convergence).
    - When D < -backwardation_threshold: long VIX futures (backwardation,
      futures underpriced, expect convergence).

    Data expectations:
        data["VIX"] : VIX spot index (Close column).
        data["UX1"] : Front-month VIX futures (Close column).
        kwargs["days_to_expiry"] : int, business days until settlement.

    Parameters
    ----------
    symbols : list[str]
        Should include VIX spot symbol and futures symbol.
    vix_symbol : str
        Symbol for VIX spot (default "VIX").
    futures_symbol : str
        Symbol for front-month VIX futures (default "UX1").
    contango_threshold : float
        Daily basis above which to go short (default 0.10).
    backwardation_threshold : float
        Daily basis below which to go long (default 0.10).
    min_dte : int
        Minimum days to expiry to enter a trade (default 5).
    """

    name: str = "VIX Futures Basis (7.2)"
    asset_classes: list[AssetClass] = [AssetClass.VOLATILITY, AssetClass.FUTURE]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "vix_symbol": "VIX",
            "futures_symbol": "UX1",
            "contango_threshold": 0.10,
            "backwardation_threshold": 0.10,
            "min_dte": 5,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        vix_df = data.get(self.vix_symbol)
        ux1_df = data.get(self.futures_symbol)

        if vix_df is None or ux1_df is None:
            return signals
        if len(vix_df) == 0 or len(ux1_df) == 0:
            return signals

        vix_spot = float(vix_df["Close"].iloc[-1])
        ux1_price = float(ux1_df["Close"].iloc[-1])

        # Days to expiry: from kwargs or estimate from data
        days_to_expiry = kwargs.get("days_to_expiry")
        if days_to_expiry is None:
            # Default estimate: ~20 business days for a monthly contract
            days_to_expiry = 20

        if days_to_expiry < self.min_dte:
            return signals

        # Compute basis and daily basis
        basis = ux1_price - vix_spot
        daily_basis = basis / days_to_expiry

        # Strength: proportional to how far D is from the threshold
        if daily_basis > self.contango_threshold:
            # Contango: short VIX futures
            excess = daily_basis - self.contango_threshold
            strength = float(min(excess / 0.20, 1.0))
            signals.append(Signal(
                timestamp=now,
                symbol=self.futures_symbol,
                signal_type=SignalType.SHORT,
                strength=strength,
                metadata={
                    "vix_spot": vix_spot,
                    "ux1_price": ux1_price,
                    "basis": float(basis),
                    "daily_basis": float(daily_basis),
                    "days_to_expiry": int(days_to_expiry),
                    "regime": "contango",
                },
            ))
        elif daily_basis < -self.backwardation_threshold:
            # Backwardation: long VIX futures
            excess = abs(daily_basis) - self.backwardation_threshold
            strength = float(min(excess / 0.20, 1.0))
            signals.append(Signal(
                timestamp=now,
                symbol=self.futures_symbol,
                signal_type=SignalType.LONG,
                strength=strength,
                metadata={
                    "vix_spot": vix_spot,
                    "ux1_price": ux1_price,
                    "basis": float(basis),
                    "daily_basis": float(daily_basis),
                    "days_to_expiry": int(days_to_expiry),
                    "regime": "backwardation",
                },
            ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.vix_symbol, self.futures_symbol],
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            extra={"days_to_expiry": True},
        )

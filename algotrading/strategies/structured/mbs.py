"""MBS (Mortgage-Backed Securities) Trading strategy (Section 11.7).

Trade mortgage-backed securities based on prepayment speed expectations and
yield spread (option-adjusted spread, OAS) relative to Treasuries.

When prepayment speeds are expected to slow (rising rates), MBS extend in
duration and cheapen (wider OAS) -- buy.  When prepayments accelerate (falling
rates), MBS shorten in duration and richen (tighter OAS) -- sell or hedge.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class MBSTradingStrategy(Strategy):
    """MBS Trading (Section 11.7).

    Evaluates MBS attractiveness based on:
    1. OAS (Option-Adjusted Spread) vs. historical range -- wide OAS = cheap.
    2. Prepayment speed expectations -- slower prepayments = longer effective
       duration = more interest income.
    3. Yield spread vs. Treasuries -- wider spread = more carry.

    Data expectations:
        kwargs["mbs_data"]: dict[str, dict] with keys:
            "oas" (float): current option-adjusted spread in bps.
            "cpr" (float): conditional prepayment rate.
            "effective_duration" (float): option-adjusted duration.
            "coupon" (float): coupon rate.
        kwargs["treasury_yield"]: float, benchmark Treasury yield.
        kwargs["mortgage_rate"]: float, current mortgage rate.

    Parameters
    ----------
    symbols : list[str]
        MBS pool/TBA symbols.
    oas_lookback : int
        Lookback for OAS z-score (default 252).
    oas_entry_z : float
        OAS z-score to enter long (default 1.0).
    cpr_threshold : float
        CPR above which prepayment risk is too high (default 30.0).
    hedge_with_treasury : bool
        Whether to add a Treasury hedge (default True).
    treasury_symbol : str
        Treasury symbol for hedging.
    """

    name: str = "MBS Trading (11.7)"
    asset_classes: list[AssetClass] = [AssetClass.STRUCTURED, AssetClass.BOND]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "oas_lookback": 252,
            "oas_entry_z": 1.0,
            "cpr_threshold": 30.0,
            "hedge_with_treasury": True,
            "treasury_symbol": "UST_10Y",
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        mbs_data: dict[str, dict] | None = kwargs.get("mbs_data")
        if not mbs_data:
            return signals

        for symbol in self.symbols:
            df = data.get(symbol)
            info = mbs_data.get(symbol, {})

            current_oas = info.get("oas")
            cpr = info.get("cpr", 0)
            eff_duration = info.get("effective_duration", 5.0)
            coupon = info.get("coupon", 0)

            if current_oas is None:
                continue

            # Skip if prepayment risk is too high
            if cpr > self.cpr_threshold:
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.EXIT,
                    strength=0.7,
                    metadata={
                        "reason": "high_prepayment",
                        "cpr": float(cpr),
                    },
                ))
                continue

            # OAS z-score from price history (use price as proxy for OAS trend)
            oas_z = None
            if df is not None and len(df) >= self.oas_lookback:
                close = df["Close"]
                # Lower price ~ wider OAS (bond getting cheaper)
                rolling_mean = close.rolling(self.oas_lookback).mean()
                rolling_std = close.rolling(self.oas_lookback).std()

                if rolling_std.iloc[-1] > 0 and not np.isnan(rolling_std.iloc[-1]):
                    # Invert: low price z-score means wide OAS
                    price_z = (close.iloc[-1] - rolling_mean.iloc[-1]) / rolling_std.iloc[-1]
                    oas_z = -price_z  # wide OAS = low price = positive oas_z

            # Signal generation
            if oas_z is not None and oas_z > self.oas_entry_z:
                # OAS is historically wide: MBS is cheap
                strength = float(min((oas_z - self.oas_entry_z) / 2.0, 1.0))

                legs = [
                    SignalLeg(symbol=symbol, signal_type=SignalType.LONG,
                              ratio=1.0, metadata={"role": "mbs_long"}),
                ]

                # Duration hedge with Treasury
                if self.hedge_with_treasury:
                    legs.append(SignalLeg(
                        symbol=self.treasury_symbol,
                        signal_type=SignalType.SHORT,
                        ratio=eff_duration / 7.0,  # approximate Treasury duration ratio
                        metadata={"role": "duration_hedge"},
                    ))

                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    legs=legs,
                    metadata={
                        "strategy": "mbs_oas_value",
                        "oas": float(current_oas),
                        "oas_z_score": float(oas_z),
                        "cpr": float(cpr),
                        "effective_duration": float(eff_duration),
                        "coupon": float(coupon),
                    },
                ))
            elif oas_z is not None and oas_z < -self.oas_entry_z:
                # OAS is historically tight: MBS is rich
                strength = float(min((abs(oas_z) - self.oas_entry_z) / 2.0, 1.0))
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    metadata={
                        "strategy": "mbs_rich",
                        "oas": float(current_oas),
                        "oas_z_score": float(oas_z),
                    },
                ))

        return signals

    def required_data(self) -> DataRequirements:
        symbols = list(self.symbols)
        if self.hedge_with_treasury and self.treasury_symbol not in symbols:
            symbols.append(self.treasury_symbol)
        return DataRequirements(
            symbols=symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.oas_lookback + 10,
            extra={"mbs_data": True},
        )

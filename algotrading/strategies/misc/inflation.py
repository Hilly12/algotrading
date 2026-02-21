"""Inflation Trading strategies (Sections 14.1-14.2).

Implements:
- InflationSwapStrategy (14.1): Trade breakeven inflation expectations
  directly via inflation swaps or TIPS-Treasury arbitrage.
- TIPSTreasuryArbStrategy (14.2): Exploit mispricings between TIPS and
  nominal Treasury bonds based on breakeven inflation analysis.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class InflationSwapStrategy(Strategy):
    """Inflation Swap Trading (Section 14.1).

    Trade breakeven inflation via zero-coupon inflation swaps.  When the
    market-implied breakeven rate diverges from our model estimate of fair
    value (based on CPI trends, survey data, commodity prices), take a
    position to profit from convergence.

    - If market breakeven < model estimate: long inflation (receive inflation
      leg of the swap, pay fixed).
    - If market breakeven > model estimate: short inflation (pay inflation
      leg, receive fixed).

    Data expectations:
        kwargs["breakeven_rates"]: dict[str, float] mapping tenor to market breakeven.
        kwargs["inflation_forecast"]: dict with "cpi_trend", "survey_expectation",
            "commodity_signal".

    Parameters
    ----------
    symbols : list[str]
        Inflation swap tenor symbols (e.g., ["INFL_5Y", "INFL_10Y"]).
    threshold_bps : float
        Minimum divergence in bps to trade (default 15).
    """

    name: str = "Inflation Swap (14.1)"
    asset_classes: list[AssetClass] = [AssetClass.SWAP]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "threshold_bps": 15.0,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def _estimate_fair_breakeven(self, inflation_forecast: dict) -> float:
        """Estimate fair breakeven inflation from multiple inputs."""
        components: list[float] = []

        cpi_trend = inflation_forecast.get("cpi_trend")
        if cpi_trend is not None:
            components.append(cpi_trend)

        survey = inflation_forecast.get("survey_expectation")
        if survey is not None:
            components.append(survey)

        commodity_signal = inflation_forecast.get("commodity_signal")
        if commodity_signal is not None:
            # Commodities rising -> higher inflation expectation
            components.append(0.02 + commodity_signal * 0.01)

        if not components:
            return 0.025  # default 2.5%

        return float(np.mean(components))

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        breakeven_rates: dict[str, float] | None = kwargs.get("breakeven_rates")
        inflation_forecast: dict | None = kwargs.get("inflation_forecast")

        if not breakeven_rates:
            return signals

        fair_breakeven = 0.025
        if inflation_forecast:
            fair_breakeven = self._estimate_fair_breakeven(inflation_forecast)

        for symbol in self.symbols:
            market_be = breakeven_rates.get(symbol)
            if market_be is None:
                continue

            divergence_bps = (market_be - fair_breakeven) * 10000

            if abs(divergence_bps) < self.threshold_bps:
                continue

            strength = float(min(abs(divergence_bps) / 50.0, 1.0))

            if divergence_bps < -self.threshold_bps:
                # Market BE too low -> long inflation
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    metadata={
                        "strategy": "inflation_swap_long",
                        "market_breakeven": float(market_be),
                        "fair_breakeven": float(fair_breakeven),
                        "divergence_bps": float(divergence_bps),
                    },
                ))
            else:
                # Market BE too high -> short inflation
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    metadata={
                        "strategy": "inflation_swap_short",
                        "market_breakeven": float(market_be),
                        "fair_breakeven": float(fair_breakeven),
                        "divergence_bps": float(divergence_bps),
                    },
                ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=60,
            extra={"breakeven_rates": True, "inflation_forecast": True},
        )


class TIPSTreasuryArbStrategy(Strategy):
    """TIPS-Treasury Arbitrage (Section 14.2).

    The breakeven inflation rate = nominal Treasury yield - TIPS real yield.
    When breakeven differs from fair value:

    - Breakeven too low (TIPS cheap): long TIPS + short nominal Treasury.
    - Breakeven too high (TIPS rich): short TIPS + long nominal Treasury.

    Both positions are duration-matched to isolate the inflation bet.

    Parameters
    ----------
    symbols : list[str]
        [TIPS_symbol, Treasury_symbol].
    tips_symbol : str
        TIPS bond symbol.
    treasury_symbol : str
        Nominal Treasury symbol.
    fair_breakeven : float
        Estimated fair breakeven rate (default 0.025).
    threshold_bps : float
        Minimum divergence to trade (default 20 bps).
    lookback : int
        Z-score lookback (default 252).
    """

    name: str = "TIPS-Treasury Arb (14.2)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "tips_symbol": symbols[0] if len(symbols) >= 2 else "TIPS",
            "treasury_symbol": symbols[1] if len(symbols) >= 2 else "UST",
            "fair_breakeven": 0.025,
            "threshold_bps": 20.0,
            "lookback": 252,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        tips_df = data.get(self.tips_symbol)
        tsy_df = data.get(self.treasury_symbol)

        if tips_df is None or tsy_df is None:
            return signals

        min_len = min(len(tips_df), len(tsy_df))
        if min_len < self.lookback:
            return signals

        # Compute breakeven proxy from price spread
        common = tips_df.index.intersection(tsy_df.index)
        if len(common) < self.lookback:
            return signals

        tips_close = tips_df["Close"].loc[common]
        tsy_close = tsy_df["Close"].loc[common]

        # Price ratio as breakeven proxy (TIPS outperform when inflation rises)
        ratio = tips_close / tsy_close

        rolling_mean = ratio.rolling(self.lookback).mean()
        rolling_std = ratio.rolling(self.lookback).std()

        current = ratio.iloc[-1]
        mean_val = rolling_mean.iloc[-1]
        std_val = rolling_std.iloc[-1]

        if std_val <= 0 or np.isnan(std_val):
            return signals

        z_score = (current - mean_val) / std_val

        # Get duration info for hedge ratio
        bond_info: dict[str, dict] | None = kwargs.get("bond_info")
        hedge_ratio = 1.0
        if bond_info:
            tips_dur = bond_info.get(self.tips_symbol, {}).get("duration", 7.0)
            tsy_dur = bond_info.get(self.treasury_symbol, {}).get("duration", 7.0)
            if tsy_dur > 0:
                hedge_ratio = tips_dur / tsy_dur

        # Z-score based thresholds
        z_threshold = self.threshold_bps / 20.0  # rough mapping

        if z_score < -z_threshold:
            # TIPS cheap relative to Treasuries (low breakeven)
            strength = float(min(abs(z_score) / 3.0, 1.0))
            legs = [
                SignalLeg(symbol=self.tips_symbol, signal_type=SignalType.LONG,
                          ratio=1.0, metadata={"role": "long_tips"}),
                SignalLeg(symbol=self.treasury_symbol, signal_type=SignalType.SHORT,
                          ratio=hedge_ratio, metadata={"role": "short_treasury"}),
            ]
            signals.append(Signal(
                timestamp=now,
                symbol=self.tips_symbol,
                signal_type=SignalType.LONG,
                strength=strength,
                legs=legs,
                metadata={
                    "strategy": "tips_treasury_arb",
                    "direction": "long_breakeven",
                    "z_score": float(z_score),
                    "hedge_ratio": float(hedge_ratio),
                },
            ))
        elif z_score > z_threshold:
            # TIPS rich relative to Treasuries (high breakeven)
            strength = float(min(abs(z_score) / 3.0, 1.0))
            legs = [
                SignalLeg(symbol=self.tips_symbol, signal_type=SignalType.SHORT,
                          ratio=1.0, metadata={"role": "short_tips"}),
                SignalLeg(symbol=self.treasury_symbol, signal_type=SignalType.LONG,
                          ratio=hedge_ratio, metadata={"role": "long_treasury"}),
            ]
            signals.append(Signal(
                timestamp=now,
                symbol=self.tips_symbol,
                signal_type=SignalType.SHORT,
                strength=strength,
                legs=legs,
                metadata={
                    "strategy": "tips_treasury_arb",
                    "direction": "short_breakeven",
                    "z_score": float(z_score),
                    "hedge_ratio": float(hedge_ratio),
                },
            ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.tips_symbol, self.treasury_symbol],
            timeframe=Timeframe.DAILY,
            lookback_days=self.lookback + 10,
            extra={"bond_info": True},
        )

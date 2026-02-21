"""Leveraged ETF decay strategies from '151 Trading Strategies'.

Implements:
- LeveragedETFDecay (Section 4.5): Exploit the negative drift (volatility
  drag) inherent in daily-rebalanced leveraged and inverse-leveraged ETFs.

  A leveraged ETF that tracks 2x or 3x daily returns of an index suffers
  compounding losses in volatile, mean-reverting markets. Its inverse
  counterpart (-2x, -3x) suffers the same drag in the opposite direction.
  By *shorting both* the leveraged and inverse-leveraged ETF simultaneously,
  the strategy harvests the decay from both sides while remaining roughly
  market-neutral. Proceeds are invested in a Treasury ETF for carry.

  Example pair: SPXL (3x SPY) / SPXS (-3x SPY)
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.strategy import Strategy, DataRequirements
from algotrading.core.signal import Signal, SignalType
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.volatility import historical_volatility


# ---------------------------------------------------------------------------
# Section 4.5 -- Leveraged ETF Decay (Short Both Sides)
# ---------------------------------------------------------------------------

class LeveragedETFDecay(Strategy):
    """Short leveraged + inverse-leveraged ETF decay trade (Section 4.5).

    Leveraged ETFs reset daily to deliver a *constant multiple* of the
    underlying index's daily return. Over multi-day horizons, compounding
    causes a persistent negative drag proportional to the square of the
    leverage ratio times the variance of the underlying:

        Expected decay ~ -0.5 * (L^2 - L) * sigma^2 * T

    where L is the leverage factor and sigma is the annualized vol.

    The strategy:
    1. Shorts the leveraged ETF (e.g., 3x bull).
    2. Shorts the inverse-leveraged ETF (e.g., -3x bear).
    3. Allocates proceeds to a Treasury ETF (e.g. SHY, IEF, TLT) for carry.
    4. Rebalances when the short weights drift beyond *rebalance_threshold*.

    Strength of the signal scales with the expected decay, which is a
    function of realized volatility.

    Parameters
    ----------
    symbols : list[str]
        Unused by this strategy (positions are fully defined by the params).
    leveraged_symbol : str
        Ticker for the leveraged bull ETF (e.g. "SPXL").
    inverse_symbol : str
        Ticker for the inverse-leveraged bear ETF (e.g. "SPXS").
    treasury_symbol : str
        Ticker for the Treasury ETF to invest short proceeds (e.g. "SHY").
    leverage_ratio : float
        Absolute leverage factor of the ETFs (default 3.0 for 3x).
    vol_lookback : int
        Lookback in trading days for realized vol estimation (default 21).
    short_weight : float
        Portfolio weight allocated to each short leg (default 0.3 each).
    treasury_weight : float
        Portfolio weight allocated to the Treasury ETF (default 0.4).
    rebalance_threshold : float
        Rebalance when a leg's weight drifts by more than this fraction
        of target (default 0.15 = 15%).
    min_vol : float
        Minimum annualized vol of the underlying to enter the trade (default 0.10).
        When vol is too low, the expected decay is negligible.
    """

    name: str = "Leveraged ETF Decay (4.5)"
    asset_classes: list[AssetClass] = [AssetClass.ETF]

    def __init__(self, symbols: list[str] | None = None, **params: Any) -> None:
        self.symbols = symbols or []
        defaults = {
            "leveraged_symbol": "SPXL",
            "inverse_symbol": "SPXS",
            "treasury_symbol": "SHY",
            "leverage_ratio": 3.0,
            "vol_lookback": 21,
            "short_weight": 0.3,
            "treasury_weight": 0.4,
            "rebalance_threshold": 0.15,
            "min_vol": 0.10,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def _estimate_underlying_vol(self, data: dict[str, pd.DataFrame]) -> float | None:
        """Estimate the underlying index volatility from one of the leveraged ETFs."""
        for sym in [self.leveraged_symbol, self.inverse_symbol]:
            df = data.get(sym)
            if df is None or len(df) < self.vol_lookback + 2:
                continue
            close = df["Close"]
            vol_series = historical_volatility(close, window=self.vol_lookback)
            latest_vol = vol_series.iloc[-1]
            if np.isnan(latest_vol):
                continue
            # The leveraged ETF vol is approximately |L| * underlying vol
            return float(latest_vol / abs(self.leverage_ratio))
        return None

    def _expected_daily_decay(self, sigma: float) -> float:
        """Theoretical daily decay for a leveraged ETF.

        For a constant-leverage ETF with daily leverage L and underlying
        daily variance sigma_d^2:
            daily decay ~ -0.5 * (L^2 - L) * sigma_d^2

        This applies to both the bull (L) and bear (-L) versions.
        """
        L = abs(self.leverage_ratio)
        sigma_daily = sigma / np.sqrt(252)
        decay_bull = -0.5 * (L**2 - L) * sigma_daily**2
        decay_bear = -0.5 * (L**2 + L) * sigma_daily**2  # inverse: L -> -L
        return decay_bull + decay_bear  # total decay from shorting both

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Validate that we have data for both leveraged ETFs
        lev_df = data.get(self.leveraged_symbol)
        inv_df = data.get(self.inverse_symbol)
        if lev_df is None or inv_df is None:
            return signals
        if len(lev_df) < self.vol_lookback + 2 or len(inv_df) < self.vol_lookback + 2:
            return signals

        # Estimate underlying vol
        underlying_vol = self._estimate_underlying_vol(data)
        if underlying_vol is None or underlying_vol < self.min_vol:
            # Vol too low -- expected decay is negligible
            return signals

        expected_decay = self._expected_daily_decay(underlying_vol)
        # Strength based on expected decay magnitude (more vol = stronger signal)
        strength = min(1.0, abs(expected_decay) * 252 * 10)  # scale to 0-1

        # Short the leveraged bull ETF
        signals.append(Signal(
            timestamp=now,
            symbol=self.leveraged_symbol,
            signal_type=SignalType.SHORT,
            strength=strength,
            target_weight=-self.short_weight,
            metadata={
                "underlying_vol": underlying_vol,
                "expected_daily_decay": expected_decay,
                "leverage_ratio": self.leverage_ratio,
                "leg": "leveraged_bull",
            },
        ))

        # Short the inverse-leveraged bear ETF
        signals.append(Signal(
            timestamp=now,
            symbol=self.inverse_symbol,
            signal_type=SignalType.SHORT,
            strength=strength,
            target_weight=-self.short_weight,
            metadata={
                "underlying_vol": underlying_vol,
                "expected_daily_decay": expected_decay,
                "leverage_ratio": -self.leverage_ratio,
                "leg": "inverse_bear",
            },
        ))

        # Long the Treasury ETF with the proceeds
        signals.append(Signal(
            timestamp=now,
            symbol=self.treasury_symbol,
            signal_type=SignalType.LONG,
            strength=strength,
            target_weight=self.treasury_weight,
            metadata={
                "underlying_vol": underlying_vol,
                "leg": "treasury_carry",
            },
        ))

        return signals

    def required_data(self) -> DataRequirements:
        all_symbols = [self.leveraged_symbol, self.inverse_symbol, self.treasury_symbol]
        return DataRequirements(
            symbols=all_symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.vol_lookback + 20,
        )

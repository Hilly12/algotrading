"""Multi-asset trend following ETF strategy from '151 Trading Strategies'.

Implements:
- MultiAssetTrendFollowing (Section 4.6): A systematic, long-only
  trend-following strategy across a diversified universe of asset-class
  ETFs (equities, bonds, commodities, real estate, etc.).

  For each ETF:
  1. Compute the cumulative return over a formation period T.
  2. Apply two filters:
     a. Absolute momentum: cumulative return must be positive.
     b. Trend filter: current price must be above its T'-day simple MA.
  3. Weight qualifying ETFs by their momentum-to-volatility ratio
     (risk-adjusted momentum).

  ETFs that fail either filter receive zero weight. The portfolio is
  rebalanced monthly.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.moving_averages import sma
from algotrading.indicators.volatility import historical_volatility

# ---------------------------------------------------------------------------
# Section 4.6 -- Multi-Asset Trend Following
# ---------------------------------------------------------------------------


class MultiAssetTrendFollowingConfig(Config):
    symbols: list[str]
    formation_period: int = 126
    ma_period: int = 200
    vol_lookback: int = 63
    max_weight: float = 0.25
    min_momentum: float = 0.0
    equal_weight_fallback: bool = True


class MultiAssetTrendFollowing(Strategy[MultiAssetTrendFollowingConfig]):
    """Multi-asset trend following (Section 4.6).

    Allocates across a universe of asset-class ETFs using two filters and
    risk-weighted momentum sizing:

    Filter 1 (Absolute Momentum): Only consider ETFs whose T-day cumulative
        return is positive.

    Filter 2 (Trend): Only consider ETFs whose current price is above the
        simple moving average of period T'.

    Sizing: Qualifying ETFs are weighted proportionally to their
        momentum / volatility ratio (i.e. risk-adjusted momentum). This
        naturally tilts the portfolio toward assets with strong, low-vol
        trends and away from choppy assets.

    Cash is held for any weight not allocated.

    Parameters
    ----------
    symbols : list[str]
        Universe of ETF tickers spanning multiple asset classes.
    formation_period : int
        Lookback in trading days for cumulative-return calculation (default 126).
    ma_period : int
        Moving-average lookback T' for the trend filter (default 200).
    vol_lookback : int
        Lookback in trading days for volatility estimation (default 63).
    max_weight : float
        Maximum portfolio weight for any single ETF (default 0.25).
    min_momentum : float
        Minimum cumulative return to pass absolute-momentum filter (default 0.0).
    equal_weight_fallback : bool
        If True and no ETF qualifies, stay in cash. If False, return empty
        signals (default True).
    """

    name: str = "Multi-Asset Trend Following (4.6)"
    asset_classes: list[AssetClass] = [AssetClass.ETF]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        needed = (
            max(
                self.config.formation_period,
                self.config.ma_period,
                self.config.vol_lookback,
            )
            + 1
        )
        candidate_scores: dict[str, float] = {}

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < needed:
                continue

            close = df["Close"]

            # ----------------------------------------------------------
            # Filter 1: Absolute momentum -- positive cumulative return
            # ----------------------------------------------------------
            cum_ret = close.iloc[-1] / close.iloc[-self.config.formation_period] - 1.0
            if cum_ret <= self.config.min_momentum:
                continue

            # ----------------------------------------------------------
            # Filter 2: Trend -- price above SMA(T')
            # ----------------------------------------------------------
            ma_val = sma(close, self.config.ma_period)
            if close.iloc[-1] <= ma_val.iloc[-1]:
                continue

            # ----------------------------------------------------------
            # Momentum / vol ratio for sizing
            # ----------------------------------------------------------
            vol_series = historical_volatility(close, window=self.config.vol_lookback)
            vol = vol_series.iloc[-1]
            if np.isnan(vol) or vol <= 0:
                continue

            momentum_vol_ratio = cum_ret / vol
            candidate_scores[symbol] = float(momentum_vol_ratio)

        if not candidate_scores:
            return signals

        # ------------------------------------------------------------------
        # Weight by momentum/vol ratio (all positive since cum_ret > 0)
        # ------------------------------------------------------------------
        scores = pd.Series(candidate_scores)
        raw_weights = scores / scores.sum()

        # Cap individual weights
        capped = raw_weights.clip(upper=self.config.max_weight)
        # Renormalize so total <= 1
        total = capped.sum()
        if total > 1.0:
            capped = capped / total

        for symbol, weight in capped.items():
            symbol = str(symbol)
            if weight <= 0:
                continue
            cum_ret = float(
                scores[symbol]
                * historical_volatility(
                    data[symbol]["Close"], window=self.config.vol_lookback
                ).iloc[-1]
            )
            strength = (
                min(1.0, float(scores[symbol]) / float(scores.max()))
                if scores.max() > 0
                else 0.5
            )

            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    target_weight=float(weight),
                    metadata={
                        "momentum_vol_ratio": float(scores[symbol]),
                        "target_weight": float(weight),
                        "cumulative_return": cum_ret,
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        lookback = (
            max(
                self.config.formation_period,
                self.config.ma_period,
                self.config.vol_lookback,
            )
            + 10
        )
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=lookback,
        )

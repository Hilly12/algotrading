"""FX Moving Average with HP Filter strategy (Section 8.1).

Applies a Hodrick-Prescott filter to extract the trend component from FX
exchange rates, then generates signals based on trend direction and moving
average crossovers.  When the HP trend is rising and a short MA crosses above
a long MA, go long the currency pair; vice-versa for short signals.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


def _hp_filter(series: pd.Series, lamb: float = 1600.0) -> tuple[pd.Series, pd.Series]:
    """Apply Hodrick-Prescott filter.

    Returns (trend, cycle) components.  Uses the standard matrix formulation
    when statsmodels is available, otherwise falls back to a simple
    double-exponential smoother approximation.
    """
    try:
        from statsmodels.tsa.filters.hp_filter import hpfilter

        cycle, trend = hpfilter(series.dropna(), lamb=lamb)
        return trend, cycle
    except ImportError:
        # Fallback: iterative smoothing approximation
        y = series.dropna().values.astype(float)
        n = len(y)
        if n < 4:
            return series, series * 0.0
        # Build pentadiagonal system (simplified via scipy sparse)
        try:
            from scipy import sparse
            from scipy.sparse.linalg import spsolve

            e = sparse.eye(n, format="csc")
            d2 = sparse.spdiags(
                [np.ones(n), -2 * np.ones(n), np.ones(n)],
                [0, 1, 2],
                n - 2,
                n,
                format="csc",
            )
            trend_vals = spsolve(e + lamb * d2.T @ d2, y)
        except ImportError:
            # Ultimate fallback: exponential moving average as proxy
            trend_vals = (
                pd.Series(y).ewm(span=max(int(np.sqrt(lamb)), 10)).mean().values
            )

        idx = series.dropna().index
        trend = pd.Series(trend_vals, index=idx, name="trend")
        cycle = pd.Series(y - trend_vals, index=idx, name="cycle")
        return trend, cycle


class HPFilterMovingAverageStrategyConfig(Config):
    symbols: list[str]
    short_window: int = 20
    long_window: int = 50
    hp_lambda: float = 14400.0
    trend_slope_window: int = 5


class HPFilterMovingAverageStrategy(Strategy[HPFilterMovingAverageStrategyConfig]):
    """FX Moving Average with HP filter (Section 8.1).

    1. Apply the Hodrick-Prescott filter to the close price to extract the
       trend component.
    2. Compute short and long simple moving averages on the close price.
    3. If the HP trend is rising *and* the short MA crosses above the long MA,
       go long.  If the HP trend is falling *and* the short MA crosses below
       the long MA, go short.

    Parameters
    ----------
    symbols : list[str]
        FX pair symbols (e.g., ["EURUSD", "GBPUSD"]).
    short_window : int
        Short MA lookback in days (default 20).
    long_window : int
        Long MA lookback in days (default 50).
    hp_lambda : float
        HP filter smoothing parameter (default 14400 for daily data).
    trend_slope_window : int
        Number of days over which to measure HP trend slope (default 5).
    """

    name: str = "FX HP-Filter Moving Average (8.1)"
    asset_classes: list[AssetClass] = [AssetClass.FOREX]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if (
                df is None
                or len(df)
                < self.config.long_window + self.config.trend_slope_window + 10
            ):
                continue

            close = df["Close"].dropna()
            if len(close) < self.config.long_window + 10:
                continue

            # HP filter to extract trend
            trend, _ = _hp_filter(close, lamb=self.config.hp_lambda)

            # Trend direction: slope of the trend over the last N days
            if len(trend) < self.config.trend_slope_window + 1:
                continue
            trend_slope = trend.iloc[-1] - trend.iloc[-self.config.trend_slope_window]
            trend_rising = trend_slope > 0
            trend_falling = trend_slope < 0

            # Moving averages
            short_ma = close.rolling(self.config.short_window).mean()
            long_ma = close.rolling(self.config.long_window).mean()

            if short_ma.iloc[-1] is np.nan or long_ma.iloc[-1] is np.nan:
                continue

            short_above_long = short_ma.iloc[-1] > long_ma.iloc[-1]
            short_below_long = short_ma.iloc[-1] < long_ma.iloc[-1]

            # Crossover detection: check if previous bar was opposite
            prev_short_above = (
                short_ma.iloc[-2] > long_ma.iloc[-2] if len(short_ma) > 1 else None
            )

            # Signal strength from the magnitude of divergence
            ma_spread = abs(short_ma.iloc[-1] - long_ma.iloc[-1]) / long_ma.iloc[-1]
            strength = float(min(ma_spread / 0.02, 1.0))  # normalize by 2% spread

            if trend_rising and short_above_long:
                # Crossover (freshly crossed) gets higher strength
                if prev_short_above is not None and not prev_short_above:
                    strength = min(strength + 0.2, 1.0)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        metadata={
                            "hp_trend_slope": float(trend_slope),
                            "short_ma": float(short_ma.iloc[-1]),
                            "long_ma": float(long_ma.iloc[-1]),
                            "crossover": bool(
                                prev_short_above is not None and not prev_short_above
                            ),
                        },
                    )
                )
            elif trend_falling and short_below_long:
                if prev_short_above is not None and prev_short_above:
                    strength = min(strength + 0.2, 1.0)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        metadata={
                            "hp_trend_slope": float(trend_slope),
                            "short_ma": float(short_ma.iloc[-1]),
                            "long_ma": float(long_ma.iloc[-1]),
                            "crossover": bool(
                                prev_short_above is not None and prev_short_above
                            ),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.long_window + self.config.trend_slope_window + 60,
        )

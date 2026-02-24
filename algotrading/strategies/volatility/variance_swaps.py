"""Variance Swap Trading strategy (Section 7.6).

Go long or short variance swaps based on comparison of the implied variance
(the variance swap strike) to a forecast of realized variance.  The variance
swap pays the difference between realized variance and the strike at
expiration.

- If implied variance > forecast of realized variance: sell variance (short swap).
- If implied variance < forecast of realized variance: buy variance (long swap).

This strategy is closely related to the VRP strategy but uses the variance
swap instrument directly rather than delta-hedged options.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class VarianceSwapStrategyConfig(Config):
    symbols: list[str]
    rv_window: int = 21
    rv_long_window: int = 63
    entry_ratio: float = 1.2
    forecast_blend: float = 0.7


class VarianceSwapStrategy(Strategy[VarianceSwapStrategyConfig]):
    """Variance Swap Trading (Section 7.6).

    Compares the variance swap strike (implied variance) to a forecast of
    realized variance.  Enters:
    - Short variance swap when implied / realized ratio > entry_ratio.
    - Long variance swap when implied / realized ratio < 1 / entry_ratio.

    Data expectations:
        kwargs["var_swap_strike"]: dict[str, float] mapping symbol to the
            annualized variance swap strike (in variance terms, i.e., sigma^2).
        OR: kwargs["implied_vol"]: dict[str, float] to compute implied variance
            as IV^2.

    Parameters
    ----------
    symbols : list[str]
        Underlying symbols.
    rv_window : int
        Realized variance lookback (default 21 days).
    rv_long_window : int
        Long-term RV for blended forecast (default 63 days).
    entry_ratio : float
        IV/RV ratio threshold to enter short variance (default 1.2).
    forecast_blend : float
        Weight on short-term RV vs long-term (default 0.7 short, 0.3 long).
    """

    name: str = "Variance Swap Trading (7.6)"
    asset_classes: list[AssetClass] = [AssetClass.VOLATILITY, AssetClass.SWAP]

    def _forecast_realized_variance(self, close: pd.Series) -> float:
        """Blended short/long term realized variance forecast."""
        log_rets = np.log(close / close.shift(1)).dropna()
        if len(log_rets) < self.config.rv_long_window:
            return float("nan")

        short_rv = log_rets.iloc[-self.config.rv_window :].var() * 252.0
        long_rv = log_rets.iloc[-self.config.rv_long_window :].var() * 252.0

        blended = (
            self.config.forecast_blend * short_rv
            + (1.0 - self.config.forecast_blend) * long_rv
        )
        return float(blended)

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        var_swap_strikes: dict[str, float] | None = kwargs.get("var_swap_strike")
        implied_vols: dict[str, float] | None = kwargs.get("implied_vol")

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.rv_long_window + 5:
                continue

            close = df["Close"]
            rv_forecast = self._forecast_realized_variance(close)
            if np.isnan(rv_forecast) or rv_forecast <= 0:
                continue

            # Get implied variance
            implied_var = None
            if var_swap_strikes and symbol in var_swap_strikes:
                implied_var = var_swap_strikes[symbol]
            elif implied_vols and symbol in implied_vols:
                implied_var = implied_vols[symbol] ** 2

            if implied_var is None or implied_var <= 0:
                continue

            ratio = implied_var / rv_forecast

            if ratio > self.config.entry_ratio:
                # Implied variance expensive: sell variance swap
                strength = float(min((ratio - self.config.entry_ratio) / 0.5, 1.0))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        metadata={
                            "strategy": "short_variance_swap",
                            "implied_variance": float(implied_var),
                            "realized_variance_forecast": float(rv_forecast),
                            "implied_vol": float(np.sqrt(implied_var)),
                            "realized_vol_forecast": float(np.sqrt(rv_forecast)),
                            "iv_rv_ratio": float(ratio),
                        },
                    )
                )
            elif ratio < 1.0 / self.config.entry_ratio:
                # Implied variance cheap: buy variance swap
                strength = float(
                    min((1.0 / ratio - self.config.entry_ratio) / 0.5, 1.0)
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        metadata={
                            "strategy": "long_variance_swap",
                            "implied_variance": float(implied_var),
                            "realized_variance_forecast": float(rv_forecast),
                            "implied_vol": float(np.sqrt(implied_var)),
                            "realized_vol_forecast": float(np.sqrt(rv_forecast)),
                            "iv_rv_ratio": float(ratio),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.rv_long_window + 20,
            extra={"var_swap_strike": True, "implied_vol": True},
        )

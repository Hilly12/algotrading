"""Hedging pressure strategy for commodities from '151 Trading Strategies'.

Implements:
- HedgingPressureStrategy (Section 9.2): Uses the concept from Commitment of
  Traders (COT) data. When hedgers (commercial traders / producers) are net short,
  it implies producers are hedging future production, which historically predicts
  positive futures returns. When hedgers are net long, it implies consumers are
  hedging input costs, predicting negative futures returns.

Since actual COT data requires external feeds, this implementation also supports
a proxy approach: using open interest changes combined with price momentum to
infer hedging pressure direction.

Proxy logic:
- Rising open interest + falling prices -> hedgers (producers) are adding short
  hedges -> net short hedging pressure -> expect positive returns (go LONG).
- Rising open interest + rising prices -> hedgers (consumers) are adding long
  hedges -> net long hedging pressure -> expect negative returns (go SHORT).
- Falling open interest -> hedges are being unwound -> weaker signal.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class HedgingPressureStrategyConfig(Config):
    symbols: list[str]
    oi_lookback: int = 20
    price_lookback: int = 20
    smoothing: int = 5
    long_pct: float = 0.7
    short_pct: float = 0.3
    use_cot: bool = True


class HedgingPressureStrategy(Strategy[HedgingPressureStrategyConfig]):
    """Hedging pressure strategy (Section 9.2).

    When COT data is available (passed via kwargs), the strategy computes:

        hedging_pressure = commercial_short - commercial_long

    Positive hedging_pressure means producers are net short (bullish signal).
    Negative means consumers are net long (bearish signal).

    When COT data is unavailable, uses the open-interest + price proxy:

        proxy_pressure = sign(delta_OI) * sign(-delta_price)

    where delta_OI and delta_price are changes over the lookback window.

    Parameters
    ----------
    symbols : list[str]
        Commodity futures symbols.
    oi_lookback : int
        Lookback window for open interest changes (default 20).
    price_lookback : int
        Lookback window for price momentum (default 20).
    smoothing : int
        Smoothing window for hedging pressure signal (default 5).
    long_pct : float
        Top percentile for going long (default 0.7).
    short_pct : float
        Bottom percentile for going short (default 0.3).
    use_cot : bool
        If True, attempt to use COT data from kwargs (default True).
    """

    name: str = "Hedging Pressure (9.2)"
    asset_classes: list[AssetClass] = [AssetClass.COMMODITY]

    def _compute_cot_pressure(self, cot_df: pd.DataFrame) -> float | None:
        """Compute hedging pressure from COT data.

        Expected columns: 'commercial_long', 'commercial_short', 'total_oi'
        """
        required_cols = {"commercial_long", "commercial_short"}
        if not required_cols.issubset(cot_df.columns):
            return None

        if len(cot_df) < self.config.smoothing:
            return None

        # Net hedging pressure: positive = producers net short = bullish
        net_pressure = cot_df["commercial_short"] - cot_df["commercial_long"]

        # Normalize by total OI if available
        if "total_oi" in cot_df.columns:
            total_oi = cot_df["total_oi"]
            normalized = net_pressure / total_oi.where(total_oi > 0, np.nan)
        else:
            # Normalize by rolling max for comparability
            rolling_max = net_pressure.abs().rolling(52, min_periods=4).max()
            normalized = net_pressure / rolling_max.where(rolling_max > 0, np.nan)

        # Smooth
        smoothed = normalized.rolling(self.config.smoothing).mean()
        val = smoothed.iloc[-1]
        return float(val) if not np.isnan(val) else None

    def _compute_proxy_pressure(self, df: pd.DataFrame) -> float | None:
        """Compute proxy hedging pressure from OI changes and price momentum."""
        if "Volume" not in df.columns:
            # Use volume as a proxy for open interest if OI is not available
            oi_proxy = df["Volume"]
        else:
            oi_proxy = df.get("OI", df["Volume"])

        if (
            len(df)
            < max(self.config.oi_lookback, self.config.price_lookback)
            + self.config.smoothing
        ):
            return None

        # Change in OI proxy over lookback
        oi_change = oi_proxy.diff(self.config.oi_lookback)
        # Price change over lookback
        price_change = df["Close"].diff(self.config.price_lookback)

        # Proxy pressure: positive when OI rising and price falling
        # (producers adding short hedges)
        oi_z = (
            oi_change
            / oi_change.rolling(
                self.config.oi_lookback * 2, min_periods=self.config.oi_lookback
            ).std()
        )
        price_z = (
            price_change
            / price_change.rolling(
                self.config.price_lookback * 2, min_periods=self.config.price_lookback
            ).std()
        )

        # Replace NaN/inf
        oi_z = oi_z.replace([np.inf, -np.inf], np.nan)
        price_z = price_z.replace([np.inf, -np.inf], np.nan)

        # Pressure: high OI growth + falling prices = positive (bullish)
        pressure = oi_z * (-price_z)

        # Smooth
        smoothed = pressure.rolling(self.config.smoothing).mean()
        val = smoothed.iloc[-1]
        return float(val) if not np.isnan(val) else None

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        cot_data: dict[str, pd.DataFrame] | None = kwargs.get("cot_data")

        pressure_scores: dict[str, float] = {}

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None:
                continue

            pressure = None

            # Try COT data first
            if self.config.use_cot and cot_data and symbol in cot_data:
                pressure = self._compute_cot_pressure(cot_data[symbol])

            # Fallback to proxy
            if pressure is None:
                pressure = self._compute_proxy_pressure(df)

            if pressure is not None:
                pressure_scores[symbol] = pressure

        if len(pressure_scores) < 2:
            # Not enough data for cross-sectional ranking; generate single-asset signals
            for symbol, pressure in pressure_scores.items():
                symbol = str(symbol)
                if abs(pressure) < 0.5:
                    continue
                signal_type = SignalType.LONG if pressure > 0 else SignalType.SHORT
                strength = float(np.clip(abs(pressure) / 2.0, 0.0, 1.0))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=signal_type,
                        strength=strength,
                        target_weight=strength * (1.0 if pressure > 0 else -1.0),
                        metadata={
                            "hedging_pressure": pressure,
                            "mode": "single_asset",
                            "strategy_section": "9.2",
                        },
                    )
                )
            return signals

        # Cross-sectional ranking
        scores = pd.Series(pressure_scores)
        ranks = scores.rank(pct=True)

        n_long = max(1, int((ranks >= self.config.long_pct).sum()))
        n_short = max(1, int((ranks <= self.config.short_pct).sum()))

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            pressure = pressure_scores[symbol]

            if pct_rank >= self.config.long_pct:
                # High hedging pressure (producers net short) -> go LONG
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                weight = 1.0 / n_long

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "hedging_pressure": pressure,
                            "percentile_rank": float(pct_rank),
                            "mode": "cot"
                            if (cot_data and symbol in cot_data)
                            else "proxy",
                            "strategy_section": "9.2",
                        },
                    )
                )

            elif pct_rank <= self.config.short_pct:
                # Low hedging pressure (consumers net long) -> go SHORT
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                weight = -1.0 / n_short

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "hedging_pressure": pressure,
                            "percentile_rank": float(pct_rank),
                            "mode": "cot"
                            if (cot_data and symbol in cot_data)
                            else "proxy",
                            "strategy_section": "9.2",
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=max(self.config.oi_lookback, self.config.price_lookback) * 3
            + self.config.smoothing
            + 30,
        )

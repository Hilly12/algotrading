"""Trading with pricing models strategy for commodities from '151 Trading Strategies'.

Implements:
- CostOfCarryStrategy (Section 9.6): Uses the cost-of-carry model to estimate the
  fair value of a commodity futures contract. When the market price deviates
  significantly from the model price, trade to capture the mispricing.

The cost-of-carry model for commodity futures:

    F_model = S * exp((r + c - y) * T)

where:
    S = spot price
    r = risk-free interest rate (annualized)
    c = storage/carrying cost rate (annualized)
    y = convenience yield (annualized)
    T = time to expiration in years

When the actual futures price F_market significantly exceeds F_model, the
futures are overpriced (sell futures, buy spot). When F_market < F_model,
futures are underpriced (buy futures, sell spot). In practice, this strategy
generates directional signals on the futures side.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class CostOfCarryStrategyConfig(Config):
    symbols: list[str]
    pairs: Any = None
    risk_free_rate: float = 0.05
    storage_cost: float = 0.02
    convenience_yield: float = 0.0
    time_to_expiry: float = 0.25
    entry_threshold: float = 0.02
    exit_threshold: float = 0.005
    lookback: int = 252
    mode: str = "cost_of_carry"


class CostOfCarryStrategy(Strategy[CostOfCarryStrategyConfig]):
    """Cost-of-carry pricing model strategy (Section 9.6).

    Estimates theoretical futures price using the cost-of-carry model and
    trades deviations from fair value.

    The strategy supports two modes:

    1. **With spot data**: If both spot and futures prices are available,
       directly compute F_model = S * exp((r + c - y) * T) and compare
       to F_market.

    2. **Implied convenience yield**: If only futures data is available for
       two different maturities, back out the implied convenience yield
       and trade when it deviates from its historical norm:
           y_implied = r + c - (1/T) * ln(F_far / F_near) * (1 / (T_far - T_near))

    Parameters
    ----------
    symbols : list[str]
        Commodity symbols. If pairs of (spot, futures) or (near, far) are
        provided, specify via the ``pairs`` parameter.
    pairs : list[tuple[str, str]] | None
        Explicit (spot/near, futures/far) pairs. If None, consecutive symbols
        are paired.
    risk_free_rate : float
        Annualized risk-free rate (default 0.05 = 5%).
    storage_cost : float
        Annualized storage cost rate (default 0.02 = 2%).
    convenience_yield : float
        Estimated annualized convenience yield (default 0.0). Ignored if
        using implied mode.
    time_to_expiry : float
        Time to futures expiration in years (default 0.25 = 3 months).
    entry_threshold : float
        Minimum mispricing (as % of fair value) to trigger a signal (default 0.02 = 2%).
    exit_threshold : float
        Mispricing level to exit positions (default 0.005 = 0.5%).
    lookback : int
        Rolling window for estimating implied convenience yield and its
        historical distribution (default 252).
    mode : str
        "cost_of_carry" for direct model pricing, "implied_yield" for
        implied convenience yield (default "cost_of_carry").
    """

    name: str = "Cost-of-Carry Pricing Model (9.6)"
    asset_classes: list[AssetClass] = [AssetClass.COMMODITY]

    def _get_pairs(self) -> list[tuple[str, str]]:
        """Return list of (spot/near, futures/far) pairs."""
        if self.config.pairs is not None:
            return self.config.pairs
        pairs = []
        for i in range(0, len(self.config.symbols) - 1, 2):
            pairs.append((self.config.symbols[i], self.config.symbols[i + 1]))
        return pairs

    def _cost_of_carry_model(
        self,
        spot_price: float,
        r: float,
        c: float,
        y: float,
        T: float,
    ) -> float:
        """Compute theoretical futures price via cost-of-carry model.

        F = S * exp((r + c - y) * T)
        """
        return spot_price * np.exp((r + c - y) * T)

    def _implied_convenience_yield(
        self,
        spot_price: float,
        futures_price: float,
        r: float,
        c: float,
        T: float,
    ) -> float:
        """Back out implied convenience yield from observed prices.

        y = r + c - (1/T) * ln(F/S)
        """
        if spot_price <= 0 or futures_price <= 0 or T <= 0:
            return 0.0
        return r + c - (1.0 / T) * np.log(futures_price / spot_price)

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        pairs = self._get_pairs()
        if not pairs:
            return signals

        # Allow dynamic parameters from kwargs
        r = kwargs.get("risk_free_rate", self.config.risk_free_rate)
        c = kwargs.get("storage_cost", self.config.storage_cost)
        T = kwargs.get("time_to_expiry", self.config.time_to_expiry)

        mispricing_scores: dict[str, float] = {}
        signal_details: dict[str, dict] = {}

        for spot_sym, fut_sym in pairs:
            spot_df = data.get(spot_sym)
            fut_df = data.get(fut_sym)

            if spot_df is None or fut_df is None:
                continue
            if len(spot_df) < 10 or len(fut_df) < 10:
                continue

            spot_close = spot_df["Close"]
            fut_close = fut_df["Close"]

            # Align
            aligned = pd.concat(
                [spot_close, fut_close], axis=1, keys=["spot", "fut"]
            ).dropna()

            if len(aligned) < 10:
                continue

            if self.config.mode == "cost_of_carry":
                # Direct cost-of-carry pricing
                S = aligned["spot"].iloc[-1]
                F_market = aligned["fut"].iloc[-1]

                # Use configured or estimated convenience yield
                y = self.config.convenience_yield

                # If we have enough history, estimate convenience yield from
                # the historical average basis
                if len(aligned) >= self.config.lookback:
                    historical_y = pd.Series(
                        [
                            self._implied_convenience_yield(
                                aligned["spot"].iloc[i],
                                aligned["fut"].iloc[i],
                                r,
                                c,
                                T,
                            )
                            for i in range(
                                max(0, len(aligned) - self.config.lookback),
                                len(aligned),
                            )
                        ]
                    )
                    historical_y = historical_y.replace(
                        [np.inf, -np.inf], np.nan
                    ).dropna()
                    if len(historical_y) > 20:
                        y = float(historical_y.median())

                F_model = self._cost_of_carry_model(S, r, c, y, T)

                if F_model == 0:
                    continue

                # Mispricing: positive = futures overpriced, negative = underpriced
                mispricing = (F_market - F_model) / F_model
                mispricing_scores[fut_sym] = float(mispricing)

                signal_details[fut_sym] = {
                    "spot_price": float(S),
                    "futures_price": float(F_market),
                    "model_price": float(F_model),
                    "mispricing_pct": float(mispricing * 100),
                    "implied_convenience_yield": float(y),
                    "risk_free_rate": float(r),
                    "storage_cost": float(c),
                    "time_to_expiry": float(T),
                    "spot_symbol": spot_sym,
                    "mode": "cost_of_carry",
                    "strategy_section": "9.6",
                }

            elif self.config.mode == "implied_yield":
                # Implied convenience yield approach
                if len(aligned) < self.config.lookback:
                    continue

                # Compute time series of implied convenience yield
                implied_yields = pd.Series(index=aligned.index, dtype=float)
                for i in range(len(aligned)):
                    S = aligned["spot"].iloc[i]
                    F = aligned["fut"].iloc[i]
                    implied_yields.iloc[i] = self._implied_convenience_yield(
                        S, F, r, c, T
                    )

                implied_yields = implied_yields.replace([np.inf, -np.inf], np.nan)

                # Z-score of current implied yield vs history
                window = min(self.config.lookback, len(implied_yields))
                recent = implied_yields.iloc[-window:]
                clean = recent.dropna()
                if len(clean) < 20:
                    continue

                y_mean = clean.mean()
                y_std = clean.std()
                y_current = implied_yields.iloc[-1]

                if y_std == 0 or np.isnan(y_std) or np.isnan(y_current):
                    continue

                # Z-score: positive = convenience yield unusually high = futures cheap
                y_zscore = (y_current - y_mean) / y_std

                # Map to mispricing: high convenience yield -> futures underpriced (negative mispricing)
                mispricing = float(-y_zscore * 0.01)  # scale to percentage units
                mispricing_scores[fut_sym] = mispricing

                signal_details[fut_sym] = {
                    "spot_price": float(aligned["spot"].iloc[-1]),
                    "futures_price": float(aligned["fut"].iloc[-1]),
                    "implied_convenience_yield": float(y_current),
                    "yield_mean": float(y_mean),
                    "yield_std": float(y_std),
                    "yield_zscore": float(y_zscore),
                    "mispricing_pct": float(mispricing * 100),
                    "spot_symbol": spot_sym,
                    "mode": "implied_yield",
                    "strategy_section": "9.6",
                }

        if not mispricing_scores:
            return signals

        # Generate signals based on mispricing
        for fut_sym, mispricing in mispricing_scores.items():
            fut_sym = str(fut_sym)
            details = signal_details[fut_sym]
            abs_mispricing = abs(mispricing)

            if abs_mispricing < self.config.exit_threshold:
                # Close to fair value: exit
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=fut_sym,
                        signal_type=SignalType.EXIT,
                        strength=0.0,
                        target_weight=0.0,
                        metadata={
                            **details,
                            "exit_reason": "fair_value_reached",
                        },
                    )
                )

            elif abs_mispricing >= self.config.entry_threshold:
                strength = float(
                    np.clip(
                        abs_mispricing / (self.config.entry_threshold * 3), 0.0, 1.0
                    )
                )

                if mispricing > 0:
                    # Futures overpriced relative to model -> SHORT futures
                    signal_type = SignalType.SHORT
                    target_weight = -strength * 0.5
                else:
                    # Futures underpriced relative to model -> LONG futures
                    signal_type = SignalType.LONG
                    target_weight = strength * 0.5

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=fut_sym,
                        signal_type=signal_type,
                        strength=strength,
                        target_weight=target_weight,
                        metadata=details,
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.lookback + 30,
        )

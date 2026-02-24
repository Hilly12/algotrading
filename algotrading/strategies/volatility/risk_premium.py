"""Volatility Risk Premium strategies (Sections 7.4, 7.4.1).

The volatility risk premium (VRP) is the difference between implied volatility
(priced into options) and subsequent realized volatility.  Historically,
implied vol exceeds realized vol on average, meaning option sellers earn a
premium.  These strategies systematically harvest that premium.

- VolatilityRiskPremiumStrategy (7.4): Sell options (straddles/strangles) when
  implied vol substantially exceeds a forecast of realized vol, and collect the VRP.
- GammaHedgedVRPStrategy (7.4.1): Delta-hedge the short options position to
  isolate the pure volatility bet and reduce directional risk.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class VolatilityRiskPremiumStrategyConfig(Config):
    symbols: list[str]
    rv_window: int = 21
    vrp_threshold: float = 0.03
    rv_forecast_method: str = "trailing"
    annualization_factor: Any = np.sqrt(252)


class VolatilityRiskPremiumStrategy(Strategy[VolatilityRiskPremiumStrategyConfig]):
    """Volatility Risk Premium Harvesting (Section 7.4).

    Sell ATM straddles (or strangles) when the VRP is attractive:
        VRP = IV - RV_forecast

    Where IV is current implied vol and RV_forecast is an estimate of future
    realized vol (e.g., trailing realized vol, GARCH forecast, etc.).

    When VRP > threshold, sell vol.  When VRP < -threshold (rare), buy vol.

    Data expectations:
        data[underlying] : OHLCV of the underlying.
        kwargs["implied_vol"] : dict[str, float] mapping symbol to ATM IV.
        OR: kwargs["option_chain"] for richer option data.

    Parameters
    ----------
    symbols : list[str]
        Underlying symbols to trade options on.
    rv_window : int
        Window for realized vol calculation in days (default 21).
    vrp_threshold : float
        Minimum VRP (annualized) to trigger short vol (default 0.03 = 3 vol points).
    rv_forecast_method : str
        Method: "trailing" (default), "ewma", "garch".
    """

    name: str = "Volatility Risk Premium (7.4)"
    asset_classes: list[AssetClass] = [AssetClass.VOLATILITY, AssetClass.OPTION]

    def _compute_realized_vol(self, close: pd.Series) -> float:
        """Compute annualized realized volatility."""
        log_rets = np.log(close / close.shift(1)).dropna()

        if len(log_rets) < self.config.rv_window:
            return float("nan")

        recent_rets = log_rets.iloc[-self.config.rv_window :]

        if self.config.rv_forecast_method == "ewma":
            # EWMA vol with lambda ~0.94
            ewma_var = recent_rets.ewm(span=self.config.rv_window).var().iloc[-1]
            return float(np.sqrt(ewma_var) * self.config.annualization_factor)
        elif self.config.rv_forecast_method == "garch":
            # Simple GARCH(1,1) approximation
            try:
                omega = 0.000001
                alpha = 0.1
                beta = 0.85
                var_t = recent_rets.var()
                for r in recent_rets.values:
                    var_t = omega + alpha * r**2 + beta * var_t
                return float(np.sqrt(var_t) * self.config.annualization_factor)
            except Exception:
                return float(
                    np.sqrt(recent_rets.var()) * self.config.annualization_factor
                )
        else:
            # Trailing realized vol
            return float(recent_rets.std() * self.config.annualization_factor)

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        implied_vols: dict[str, float] | None = kwargs.get("implied_vol")

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.rv_window + 5:
                continue

            close = df["Close"]
            rv = self._compute_realized_vol(close)
            if np.isnan(rv):
                continue

            # Get implied vol
            iv = None
            if implied_vols and symbol in implied_vols:
                iv = implied_vols[symbol]

            if iv is None:
                # Try to estimate from option chain if available
                option_chain = kwargs.get("option_chain")
                if option_chain is not None and hasattr(option_chain, "quotes"):
                    atm_price = float(close.iloc[-1])
                    # Find nearest ATM option
                    nearest = option_chain.nearest_strike(atm_price, "call")
                    if nearest and nearest.implied_vol:
                        iv = nearest.implied_vol
                if iv is None:
                    continue

            vrp = iv - rv

            if vrp > self.config.vrp_threshold:
                # Sell vol: short straddle
                strength = float(min(vrp / 0.10, 1.0))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        metadata={
                            "strategy": "short_vol",
                            "implied_vol": float(iv),
                            "realized_vol": float(rv),
                            "vrp": float(vrp),
                            "rv_method": self.config.rv_forecast_method,
                        },
                    )
                )
            elif vrp < -self.config.vrp_threshold:
                # Buy vol: rare, but IV < RV means options are cheap
                strength = float(min(abs(vrp) / 0.10, 1.0))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        metadata={
                            "strategy": "long_vol",
                            "implied_vol": float(iv),
                            "realized_vol": float(rv),
                            "vrp": float(vrp),
                            "rv_method": self.config.rv_forecast_method,
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=max(self.config.rv_window * 3, 63),
            need_options_chain=True,
            extra={"implied_vol": True},
        )


class GammaHedgedVRPStrategyConfig(Config):
    symbols: list[str]
    rv_window: int = 21
    vrp_threshold: float = 0.03
    rehedge_delta_threshold: float = 0.10
    annualization_factor: Any = np.sqrt(252)


class GammaHedgedVRPStrategy(Strategy[GammaHedgedVRPStrategyConfig]):
    """Gamma-Hedged Volatility Risk Premium (Section 7.4.1).

    Same VRP harvesting logic, but delta-hedge the short options position
    to isolate the pure volatility bet.  This reduces P&L variance from
    directional moves and focuses the exposure on gamma/vega.

    The strategy outputs multi-leg signals: short straddle + delta hedge
    in the underlying.

    Parameters
    ----------
    symbols : list[str]
        Underlying symbols.
    rv_window : int
        Realized vol window (default 21).
    vrp_threshold : float
        VRP threshold (default 0.03).
    rehedge_delta_threshold : float
        Rehedge when net delta exceeds this (default 0.10).
    """

    name: str = "Gamma-Hedged VRP (7.4.1)"
    asset_classes: list[AssetClass] = [AssetClass.VOLATILITY, AssetClass.OPTION]

    def _compute_realized_vol(self, close: pd.Series) -> float:
        """Trailing realized vol."""
        log_rets = np.log(close / close.shift(1)).dropna()
        if len(log_rets) < self.config.rv_window:
            return float("nan")
        return float(
            log_rets.iloc[-self.config.rv_window :].std()
            * self.config.annualization_factor
        )

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        implied_vols: dict[str, float] | None = kwargs.get("implied_vol")
        # Delta info: kwargs["deltas"] = dict[str, float] for net delta of position
        deltas: dict[str, float] | None = kwargs.get("deltas")

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.rv_window + 5:
                continue

            close = df["Close"]
            rv = self._compute_realized_vol(close)
            if np.isnan(rv):
                continue

            iv = None
            if implied_vols and symbol in implied_vols:
                iv = implied_vols[symbol]
            if iv is None:
                continue

            vrp = iv - rv

            if vrp <= self.config.vrp_threshold:
                continue

            strength = float(min(vrp / 0.10, 1.0))
            spot = float(close.iloc[-1])

            # Short straddle legs (ATM call + ATM put)
            call_symbol = f"{symbol}_ATM_CALL"
            put_symbol = f"{symbol}_ATM_PUT"

            # Estimate delta of the straddle (~0 for ATM straddle, but compute net)
            # ATM call delta ~ 0.5, ATM put delta ~ -0.5, net ~ 0
            straddle_delta = 0.0

            # If we have existing position delta, compute hedge needed
            net_delta = straddle_delta
            if deltas and symbol in deltas:
                net_delta = deltas[symbol]

            legs = [
                SignalLeg(
                    symbol=call_symbol,
                    signal_type=SignalType.SHORT,
                    ratio=1.0,
                    metadata={"role": "short_call", "strike": spot},
                ),
                SignalLeg(
                    symbol=put_symbol,
                    signal_type=SignalType.SHORT,
                    ratio=1.0,
                    metadata={"role": "short_put", "strike": spot},
                ),
            ]

            # Add delta hedge if net delta is significant
            if abs(net_delta) > self.config.rehedge_delta_threshold:
                hedge_direction = SignalType.LONG if net_delta < 0 else SignalType.SHORT
                legs.append(
                    SignalLeg(
                        symbol=symbol,
                        signal_type=hedge_direction,
                        ratio=abs(net_delta),
                        metadata={"role": "delta_hedge"},
                    )
                )

            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    legs=legs,
                    metadata={
                        "strategy": "gamma_hedged_vrp",
                        "implied_vol": float(iv),
                        "realized_vol": float(rv),
                        "vrp": float(vrp),
                        "net_delta": float(net_delta),
                        "spot": spot,
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=max(self.config.rv_window * 3, 63),
            need_options_chain=True,
            extra={"implied_vol": True, "deltas": True},
        )

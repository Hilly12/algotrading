"""Risk hedging with futures from '151 Trading Strategies'.

Implements:
- OptimalHedgeStrategy (Section 10.1): Compute optimal hedge ratio h* = rho * (sigma_S / sigma_F)
  and the number of contracts needed. Generates hedge signals based on portfolio exposure.
- CrossHedgeStrategy (Section 10.1.1): Hedge with correlated but different futures when a
  direct hedge is unavailable. Uses regression-based hedge ratio on the closest correlated contract.
- InterestRateHedgeStrategy (Section 10.1.2): Duration-based hedge ratio with Treasury futures
  to hedge interest rate risk in a bond/fixed-income portfolio.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.regression import ols_regression

# ---------------------------------------------------------------------------
# Section 10.1 -- Optimal Hedge Ratio
# ---------------------------------------------------------------------------


class OptimalHedgeStrategyConfig(Config):
    symbols: list[str]
    contract_size: float = 1.0
    portfolio_value: float = 1_000_000.0
    vol_window: int = 60
    corr_window: int = 60
    rebalance_threshold: float = 0.05


class OptimalHedgeStrategy(Strategy[OptimalHedgeStrategyConfig]):
    """Optimal hedge ratio strategy (Section 10.1).

    Computes the minimum-variance hedge ratio:
        h* = rho(S, F) * (sigma_S / sigma_F)

    where S is the spot asset, F is the futures contract, rho is the
    correlation between spot and futures price changes, and sigma is the
    standard deviation of price changes.

    The number of futures contracts to trade is:
        N* = h* * (Q_A / Q_F)

    where Q_A is the size of the position being hedged and Q_F is the
    size of one futures contract.

    Parameters
    ----------
    symbols : list[str]
        First symbol is the spot/cash asset, second is the futures contract.
    contract_size : float
        Size of one futures contract (default 1.0).
    portfolio_value : float
        Notional value of the portfolio to hedge (default 1_000_000).
    vol_window : int
        Rolling window for volatility and correlation estimation (default 60).
    corr_window : int
        Rolling window for correlation estimation (default 60).
    rebalance_threshold : float
        Minimum change in hedge ratio to trigger rebalancing (default 0.05).
    """

    name: str = "Optimal Hedge Ratio (10.1)"
    asset_classes: list[AssetClass] = [AssetClass.FUTURE]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        if len(self.config.symbols) < 2:
            return signals

        spot_sym = self.config.symbols[0]
        fut_sym = self.config.symbols[1]

        spot_df = data.get(spot_sym)
        fut_df = data.get(fut_sym)

        if spot_df is None or fut_df is None:
            return signals

        min_len = self.config.vol_window + 10
        if len(spot_df) < min_len or len(fut_df) < min_len:
            return signals

        # Price changes (returns) for spot and futures
        spot_returns = spot_df["Close"].pct_change().dropna()
        fut_returns = fut_df["Close"].pct_change().dropna()

        # Align the two series on a common index
        aligned = pd.concat(
            [spot_returns, fut_returns], axis=1, keys=["spot", "fut"]
        ).dropna()
        if len(aligned) < self.config.vol_window:
            return signals

        # Rolling volatilities
        sigma_s = aligned["spot"].rolling(self.config.vol_window).std().iloc[-1]
        sigma_f = aligned["fut"].rolling(self.config.vol_window).std().iloc[-1]

        # Rolling correlation
        rho = (
            aligned["spot"]
            .rolling(self.config.corr_window)
            .corr(aligned["fut"])
            .iloc[-1]
        )

        if sigma_f == 0 or np.isnan(rho) or np.isnan(sigma_s):
            return signals

        # Optimal hedge ratio
        h_star = rho * (sigma_s / sigma_f)

        # Number of contracts
        spot_price = spot_df["Close"].iloc[-1]
        position_units = self.config.portfolio_value / spot_price
        n_contracts = h_star * (position_units / self.config.contract_size)

        # Determine hedge direction: if we are long the spot, we short futures
        # The hedge signal is SHORT futures (opposing the spot exposure)
        hedge_weight = -h_star  # negative = short futures to hedge long spot

        signals.append(
            Signal(
                timestamp=now,
                symbol=fut_sym,
                signal_type=SignalType.SHORT,
                strength=min(abs(h_star), 1.0),
                target_weight=hedge_weight,
                target_quantity=n_contracts,
                metadata={
                    "hedge_ratio": float(h_star),
                    "correlation": float(rho),
                    "spot_volatility": float(sigma_s),
                    "futures_volatility": float(sigma_f),
                    "n_contracts": float(n_contracts),
                    "strategy_section": "10.1",
                },
            )
        )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=max(self.config.vol_window, self.config.corr_window) + 30,
        )


# ---------------------------------------------------------------------------
# Section 10.1.1 -- Cross-Hedging
# ---------------------------------------------------------------------------


class CrossHedgeStrategyConfig(Config):
    symbols: list[str]
    vol_window: int = 60
    min_r_squared: float = 0.3
    contract_size: float = 1.0
    portfolio_value: float = 1_000_000.0


class CrossHedgeStrategy(Strategy[CrossHedgeStrategyConfig]):
    """Cross-hedging strategy (Section 10.1.1).

    When a direct futures hedge is unavailable, hedge with a correlated but
    different futures contract. The hedge ratio is estimated via OLS regression
    of spot price changes on futures price changes:

        delta_S = alpha + beta * delta_F + epsilon

    The optimal cross-hedge ratio is the regression beta. The strategy selects
    the best hedging instrument from a list of candidate futures based on
    highest R-squared.

    Parameters
    ----------
    symbols : list[str]
        First symbol is the asset to hedge. Remaining symbols are candidate
        futures contracts for cross-hedging.
    vol_window : int
        Rolling window for estimation (default 60).
    min_r_squared : float
        Minimum R-squared to accept a cross-hedge (default 0.3).
    contract_size : float
        Size of one futures contract (default 1.0).
    portfolio_value : float
        Notional value of the portfolio to hedge (default 1_000_000).
    """

    name: str = "Cross-Hedge (10.1.1)"
    asset_classes: list[AssetClass] = [AssetClass.FUTURE]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        if len(self.config.symbols) < 2:
            return signals

        spot_sym = self.config.symbols[0]
        candidate_futures = self.config.symbols[1:]

        spot_df = data.get(spot_sym)
        if spot_df is None or len(spot_df) < self.config.vol_window + 10:
            return signals

        spot_changes = spot_df["Close"].diff().dropna()

        best_r2 = -1.0
        best_beta = 0.0
        best_fut_sym = ""
        best_alpha = 0.0

        for fut_sym in candidate_futures:
            fut_df = data.get(fut_sym)
            if fut_df is None or len(fut_df) < self.config.vol_window + 10:
                continue

            fut_changes = fut_df["Close"].diff().dropna()

            # Align and use the most recent vol_window observations
            aligned = pd.concat(
                [spot_changes, fut_changes], axis=1, keys=["spot", "fut"]
            ).dropna()

            if len(aligned) < self.config.vol_window:
                continue

            window_data = aligned.iloc[-self.config.vol_window :]
            result = ols_regression(
                window_data["spot"],
                window_data[["fut"]],
            )

            r2 = result["r_squared"]
            if r2 > best_r2:
                best_r2 = r2
                best_beta = result["betas"].get("fut", 0.0)
                best_alpha = result["alpha"]
                best_fut_sym = fut_sym

        if best_r2 < self.config.min_r_squared or not best_fut_sym:
            return signals

        # Cross-hedge ratio is the regression beta
        h_star = best_beta
        spot_price = spot_df["Close"].iloc[-1]
        position_units = self.config.portfolio_value / spot_price
        n_contracts = h_star * (position_units / self.config.contract_size)

        signal_type = SignalType.SHORT if h_star > 0 else SignalType.LONG
        hedge_weight = -h_star

        signals.append(
            Signal(
                timestamp=now,
                symbol=best_fut_sym,
                signal_type=signal_type,
                strength=min(best_r2, 1.0),  # R-squared as confidence measure
                target_weight=hedge_weight,
                target_quantity=abs(n_contracts),
                metadata={
                    "cross_hedge_ratio": float(h_star),
                    "r_squared": float(best_r2),
                    "regression_alpha": float(best_alpha),
                    "n_contracts": float(n_contracts),
                    "hedged_asset": spot_sym,
                    "strategy_section": "10.1.1",
                },
            )
        )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.vol_window + 30,
        )


# ---------------------------------------------------------------------------
# Section 10.1.2 -- Interest Rate Risk Hedging
# ---------------------------------------------------------------------------


class InterestRateHedgeStrategyConfig(Config):
    symbols: list[str]
    portfolio_duration: float = 5.0
    target_duration: float = 0.0
    portfolio_value: float = 1_000_000.0
    ctd_duration: float = 6.5
    contract_size: float = 100_000.0
    duration_tolerance: float = 0.25


class InterestRateHedgeStrategy(Strategy[InterestRateHedgeStrategyConfig]):
    """Duration-based interest rate hedge (Section 10.1.2).

    Uses Treasury futures to hedge interest rate risk. The number of
    futures contracts is:

        N* = -(D_P * P) / (D_F * F * contract_size)

    where:
        D_P = duration of the portfolio (or target duration change)
        P   = portfolio value
        D_F = duration of the cheapest-to-deliver bond underlying the future
        F   = futures price

    The strategy monitors the portfolio's duration exposure and generates
    signals to maintain a target duration. If the portfolio duration exceeds
    the target, short Treasury futures; if below, go long.

    Parameters
    ----------
    symbols : list[str]
        Treasury futures symbols (e.g., ['ZN', 'ZB'] for 10-year, 30-year).
    portfolio_duration : float
        Current modified duration of the portfolio (default 5.0).
    target_duration : float
        Target duration to achieve (default 0.0 for full hedge).
    portfolio_value : float
        Notional value of the portfolio (default 1_000_000).
    ctd_duration : float
        Duration of the cheapest-to-deliver bond (default 6.5 for 10-year).
    contract_size : float
        Notional of one futures contract (default 100_000).
    duration_tolerance : float
        Tolerance band around target duration (default 0.25).
    """

    name: str = "Interest Rate Hedge (10.1.2)"
    asset_classes: list[AssetClass] = [AssetClass.FUTURE, AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Allow dynamic portfolio duration from kwargs
        portfolio_duration = kwargs.get(
            "portfolio_duration", self.config.portfolio_duration
        )
        target_duration = kwargs.get("target_duration", self.config.target_duration)

        duration_gap = portfolio_duration - target_duration

        # If within tolerance, no hedge needed
        if abs(duration_gap) < self.config.duration_tolerance:
            return signals

        for fut_sym in self.config.symbols:
            fut_df = data.get(fut_sym)
            if fut_df is None or len(fut_df) < 2:
                continue

            fut_price = fut_df["Close"].iloc[-1]

            # Duration-based hedge ratio
            # N* = -(duration_gap * portfolio_value) / (D_F * F * contract_size / 100)
            # Futures prices are quoted per 100 of par
            dv01_portfolio = (duration_gap / 100.0) * self.config.portfolio_value
            dv01_future = (
                (self.config.ctd_duration / 100.0)
                * (fut_price / 100.0)
                * self.config.contract_size
            )

            if dv01_future == 0:
                continue

            n_contracts = -dv01_portfolio / dv01_future

            # Estimate recent yield change from futures price change
            # Approximate: delta_yield ~ -delta_price / (duration * price)
            if len(fut_df) >= 21:
                price_change_20d = (
                    fut_df["Close"].iloc[-1] / fut_df["Close"].iloc[-21] - 1.0
                )
            else:
                price_change_20d = 0.0

            # Strength: proportional to how far duration is from target
            strength = min(abs(duration_gap) / max(portfolio_duration, 1.0), 1.0)

            if n_contracts < 0:
                # Short futures to reduce duration
                signal_type = SignalType.SHORT
                target_weight = (
                    n_contracts
                    * self.config.contract_size
                    * fut_price
                    / self.config.portfolio_value
                )
            else:
                # Long futures to increase duration
                signal_type = SignalType.LONG
                target_weight = (
                    n_contracts
                    * self.config.contract_size
                    * fut_price
                    / self.config.portfolio_value
                )

            signals.append(
                Signal(
                    timestamp=now,
                    symbol=fut_sym,
                    signal_type=signal_type,
                    strength=strength,
                    target_weight=target_weight,
                    target_quantity=abs(n_contracts),
                    metadata={
                        "duration_gap": float(duration_gap),
                        "portfolio_duration": float(portfolio_duration),
                        "target_duration": float(target_duration),
                        "n_contracts": float(n_contracts),
                        "ctd_duration": float(self.config.ctd_duration),
                        "futures_price": float(fut_price),
                        "recent_price_change_20d": float(price_change_20d),
                        "strategy_section": "10.1.2",
                    },
                )
            )

            # Only hedge with the first available futures contract
            break

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=60,
        )

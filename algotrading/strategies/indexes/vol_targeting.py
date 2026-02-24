"""Index volatility targeting strategy from '151 Trading Strategies'.

Implements:
- VolatilityTargeting (Section 6.5): Dynamically rebalance between an
  index (or index ETF) and a risk-free asset to maintain a constant
  target portfolio volatility sigma*.

  Portfolio weight in the risky asset:
      w = sigma* / sigma_realized

  where sigma_realized is the recent annualized volatility of the index.
  Rebalance only when the weight change exceeds a threshold kappa to
  avoid excessive turnover.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.volatility import ewma_volatility, historical_volatility

# ---------------------------------------------------------------------------
# Section 6.5 -- Index Volatility Targeting
# ---------------------------------------------------------------------------


class VolatilityTargetingConfig(Config):
    symbols: list[str]
    index_symbol: str = "SPY"
    riskfree_symbol: str = "SHY"
    target_vol: float = 0.10
    vol_lookback: int = 21
    vol_method: str = "ewma"
    max_leverage: float = 2.0
    min_weight: float = 0.0
    rebalance_threshold: float = 0.10


class VolatilityTargeting(Strategy[VolatilityTargetingConfig]):
    """Constant-volatility portfolio targeting (Section 6.5).

    Many institutional investors scale their index exposure dynamically
    so that the portfolio's realized volatility stays approximately
    constant. When vol is low, leverage up; when vol is high, de-lever.

    The target weight in the risky index asset is:

        w_t = sigma* / sigma_hat_t

    where sigma* is the target annualized volatility and sigma_hat_t is
    the estimated current volatility.

    Constraints:
    - w is capped at *max_leverage* (no infinite leverage in low-vol).
    - w is floored at 0 (fully in risk-free) when vol is extremely high.
    - Rebalance only when |delta_w / w_prev| > kappa (turnover filter).

    The risk-free asset (e.g. SHY, BIL) absorbs 1 - w.

    Parameters
    ----------
    symbols : list[str]
        Typically [index_symbol, riskfree_symbol].
    index_symbol : str
        Ticker for the risky index asset (default "SPY").
    riskfree_symbol : str
        Ticker for the risk-free asset (default "SHY").
    target_vol : float
        Target annualized portfolio volatility sigma* (default 0.10 = 10%).
    vol_lookback : int
        Lookback for vol estimation in trading days (default 21).
    vol_method : str
        Volatility estimator: "historical" or "ewma" (default "ewma").
    max_leverage : float
        Maximum weight in the risky asset (default 2.0).
    min_weight : float
        Minimum weight in the risky asset (default 0.0).
    rebalance_threshold : float
        Minimum relative weight change |delta_w / w_prev| to trigger
        rebalance (kappa). Default 0.10 (10%).
    """

    name: str = "Volatility Targeting (6.5)"
    asset_classes: list[AssetClass] = [AssetClass.INDEX, AssetClass.ETF]

    def _estimate_vol(self, close: pd.Series) -> float:
        """Estimate current annualized volatility."""
        if self.config.vol_method == "ewma":
            vol_series = ewma_volatility(close, span=self.config.vol_lookback)
        else:
            vol_series = historical_volatility(close, window=self.config.vol_lookback)
        v = vol_series.iloc[-1]
        return float(v) if not np.isnan(v) else 0.0

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        index_df = data.get(self.config.index_symbol)
        if index_df is None or len(index_df) < self.config.vol_lookback + 2:
            return signals

        close = index_df["Close"]
        current_vol = self._estimate_vol(close)

        if current_vol <= 0:
            # Cannot estimate vol -- stay fully in risk-free
            return [
                Signal(
                    timestamp=now,
                    symbol=self.config.riskfree_symbol,
                    signal_type=SignalType.LONG,
                    strength=0.5,
                    target_weight=1.0,
                    metadata={"reason": "zero_vol_estimate"},
                ),
            ]

        # ------------------------------------------------------------------
        # Compute target weight
        # ------------------------------------------------------------------
        raw_weight = self.config.target_vol / current_vol
        weight = float(
            np.clip(raw_weight, self.config.min_weight, self.config.max_leverage)
        )
        riskfree_weight = 1.0 - weight

        # ------------------------------------------------------------------
        # Rebalance threshold filter
        # ------------------------------------------------------------------
        if self._prev_weight is not None and self._prev_weight > 0:
            relative_change = abs(weight - self._prev_weight) / self._prev_weight
            if relative_change < self.config.rebalance_threshold:
                # Change is too small -- no rebalance
                return signals

        self._prev_weight = weight

        # ------------------------------------------------------------------
        # Generate signals
        # ------------------------------------------------------------------
        strength = min(1.0, abs(weight - 1.0) + 0.5)  # higher when further from 1x

        signals.append(
            Signal(
                timestamp=now,
                symbol=self.config.index_symbol,
                signal_type=SignalType.LONG,
                strength=strength,
                target_weight=weight,
                metadata={
                    "current_vol": current_vol,
                    "target_vol": self.config.target_vol,
                    "raw_weight": float(raw_weight),
                    "clamped_weight": weight,
                },
            )
        )

        if riskfree_weight > 0:
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.riskfree_symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    target_weight=riskfree_weight,
                    metadata={
                        "current_vol": current_vol,
                        "riskfree_allocation": riskfree_weight,
                    },
                )
            )
        elif riskfree_weight < 0:
            # Leveraged scenario -- effectively borrowing at risk-free rate
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.riskfree_symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    target_weight=riskfree_weight,
                    metadata={
                        "current_vol": current_vol,
                        "leverage_borrowing": -riskfree_weight,
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        all_symbols = list(
            set(
                self.config.symbols
                + [self.config.index_symbol, self.config.riskfree_symbol]
            )
        )
        return DataRequirements(
            symbols=all_symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.vol_lookback + 20,
        )

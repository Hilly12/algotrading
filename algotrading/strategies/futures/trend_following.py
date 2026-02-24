"""Trend following / momentum strategies for futures from '151 Trading Strategies'.

Implements:
- TrendFollowingStrategy (Section 10.4): Use moving average crossover and breakout
  signals across multiple futures markets. Combines time-series momentum (absolute
  returns over a lookback period) with position sizing based on inverse volatility.

This is a classic managed-futures / CTA-style strategy. Each futures market gets
an independent trend signal, and capital is allocated proportionally to inverse
volatility so that each market contributes approximately equal risk.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.moving_averages import ema, sma
from algotrading.indicators.volatility import atr, historical_volatility


class TrendFollowingStrategyConfig(Config):
    symbols: list[str]
    fast_ma: int = 20
    slow_ma: int = 60
    breakout_window: int = 40
    momentum_lookback: int = 252
    vol_lookback: int = 60
    signal_weights: Any = {"ma": 0.4, "breakout": 0.3, "tsmom": 0.3}
    vol_target: float = 0.10
    use_ema: bool = True


class TrendFollowingStrategy(Strategy[TrendFollowingStrategyConfig]):
    """Trend following / momentum strategy for futures (Section 10.4).

    Combines three complementary trend signals for each futures market:

    1. **Moving average crossover**: Fast EMA crosses above slow SMA -> bullish.
       Crosses below -> bearish. This captures medium-term trend direction.

    2. **Breakout / channel**: Price above the N-day high -> bullish.
       Below the N-day low -> bearish. This is the classic Donchian channel /
       turtle-trading signal.

    3. **Time-series momentum (TSMOM)**: If cumulative return over the lookback
       period is positive, go long; if negative, go short. This is the absolute
       (not relative/cross-sectional) momentum signal.

    Signals are combined using a weighted vote. Position sizing uses inverse
    volatility so each market contributes roughly equal risk.

    Parameters
    ----------
    symbols : list[str]
        Futures symbols to trade.
    fast_ma : int
        Fast moving average period (default 20).
    slow_ma : int
        Slow moving average period (default 60).
    breakout_window : int
        Donchian channel lookback (default 40).
    momentum_lookback : int
        Time-series momentum lookback in days (default 252).
    vol_lookback : int
        Volatility estimation window (default 60).
    signal_weights : dict
        Weights for combining signals: {"ma": w1, "breakout": w2, "tsmom": w3}.
        Default {"ma": 0.4, "breakout": 0.3, "tsmom": 0.3}.
    vol_target : float
        Annualized volatility target per position (default 0.10 = 10%).
    use_ema : bool
        If True, use EMA for fast MA; otherwise use SMA (default True).
    """

    name: str = "Trend Following / Momentum (10.4)"
    asset_classes: list[AssetClass] = [AssetClass.FUTURE]

    def _compute_ma_signal(self, close: pd.Series) -> float:
        """Moving average crossover signal in [-1, +1]."""
        if self.config.use_ema:
            fast = ema(close, self.config.fast_ma)
        else:
            fast = sma(close, self.config.fast_ma)
        slow = sma(close, self.config.slow_ma)

        # Current values
        fast_val = fast.iloc[-1]
        slow_val = slow.iloc[-1]

        if np.isnan(fast_val) or np.isnan(slow_val) or slow_val == 0:
            return 0.0

        # Normalized difference: how far apart are the MAs relative to price level
        spread = (fast_val - slow_val) / slow_val
        # Clip to [-1, 1] range; use a threshold to scale
        return float(np.clip(spread * 20.0, -1.0, 1.0))

    def _compute_breakout_signal(
        self, high: pd.Series, low: pd.Series, close: pd.Series
    ) -> float:
        """Donchian channel breakout signal in [-1, +1]."""
        if len(high) < self.config.breakout_window + 1:
            return 0.0

        # Channel based on prior breakout_window days (excluding today)
        channel_high = high.iloc[-(self.config.breakout_window + 1) : -1].max()
        channel_low = low.iloc[-(self.config.breakout_window + 1) : -1].min()
        current_close = close.iloc[-1]

        if channel_high == channel_low:
            return 0.0

        # Position within channel normalized to [-1, +1]
        position_in_channel = (current_close - channel_low) / (
            channel_high - channel_low
        )

        if current_close >= channel_high:
            return 1.0  # breakout above
        elif current_close <= channel_low:
            return -1.0  # breakout below
        else:
            # Scale linearly: 0.5 at midpoint, approaches +/-1 near boundaries
            return float(np.clip(2.0 * position_in_channel - 1.0, -1.0, 1.0))

    def _compute_tsmom_signal(self, close: pd.Series) -> float:
        """Time-series momentum signal in [-1, +1]."""
        if len(close) < self.config.momentum_lookback + 1:
            return 0.0

        # Cumulative return over the lookback period
        ret = close.iloc[-1] / close.iloc[-self.config.momentum_lookback] - 1.0

        if np.isnan(ret):
            return 0.0

        # Volatility of returns for normalization
        daily_rets = close.pct_change().dropna()
        if len(daily_rets) < self.config.vol_lookback:
            return float(np.sign(ret))

        vol = daily_rets.iloc[-self.config.vol_lookback :].std() * np.sqrt(252)
        if vol == 0 or np.isnan(vol):
            return float(np.sign(ret))

        # Risk-adjusted momentum: Sharpe-like ratio
        annualized_ret = ret * (252 / self.config.momentum_lookback)
        sharpe = annualized_ret / vol
        return float(np.clip(sharpe / 2.0, -1.0, 1.0))

    def _compute_inverse_vol_weight(
        self, vol_dict: dict[str, float]
    ) -> dict[str, float]:
        """Compute inverse-volatility weights across all symbols."""
        if not vol_dict:
            return {}

        inv_vols = {sym: 1.0 / v for sym, v in vol_dict.items() if v > 0}
        total_inv_vol = sum(inv_vols.values())

        if total_inv_vol == 0:
            n = len(vol_dict)
            return {sym: 1.0 / n for sym in vol_dict}

        return {sym: iv / total_inv_vol for sym, iv in inv_vols.items()}

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        weights = self.config.signal_weights
        w_ma = weights.get("ma", 0.4)
        w_bo = weights.get("breakout", 0.3)
        w_ts = weights.get("tsmom", 0.3)

        # First pass: compute volatilities for position sizing
        symbol_vols: dict[str, float] = {}
        symbol_composites: dict[str, float] = {}
        symbol_details: dict[str, dict] = {}

        min_len = (
            max(
                self.config.slow_ma,
                self.config.breakout_window,
                self.config.momentum_lookback,
                self.config.vol_lookback,
            )
            + 10
        )

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < min_len:
                continue

            close = df["Close"]
            high = df["High"]
            low = df["Low"]

            # Individual signals
            ma_sig = self._compute_ma_signal(close)
            bo_sig = self._compute_breakout_signal(high, low, close)
            ts_sig = self._compute_tsmom_signal(close)

            # Composite signal: weighted average
            composite = w_ma * ma_sig + w_bo * bo_sig + w_ts * ts_sig

            # Annualized volatility
            vol = historical_volatility(close, window=self.config.vol_lookback).iloc[-1]
            if np.isnan(vol) or vol <= 0:
                vol = close.pct_change().std() * np.sqrt(252)
            if np.isnan(vol) or vol <= 0:
                continue

            symbol_vols[symbol] = float(vol)
            symbol_composites[symbol] = float(composite)
            symbol_details[symbol] = {
                "ma_signal": float(ma_sig),
                "breakout_signal": float(bo_sig),
                "tsmom_signal": float(ts_sig),
                "composite_signal": float(composite),
                "annualized_vol": float(vol),
            }

        # Inverse-volatility weights
        inv_vol_weights = self._compute_inverse_vol_weight(symbol_vols)

        # Second pass: generate signals
        for symbol, composite in symbol_composites.items():
            symbol = str(symbol)
            if abs(composite) < 0.1:
                # Signal too weak: no position
                continue

            vol = symbol_vols[symbol]
            inv_w = inv_vol_weights.get(symbol, 0.0)

            # Position size: vol-target scaling
            # weight = (vol_target / vol) * inv_vol_weight * sign(composite)
            vol_scalar = self.config.vol_target / vol if vol > 0 else 0.0
            target_weight = float(composite * vol_scalar * inv_w)

            strength = float(np.clip(abs(composite), 0.0, 1.0))

            if composite > 0:
                signal_type = SignalType.LONG
            else:
                signal_type = SignalType.SHORT

            details = symbol_details[symbol]
            current_atr = atr(
                data[symbol]["High"],
                data[symbol]["Low"],
                data[symbol]["Close"],
                self.config.vol_lookback,
            ).iloc[-1]

            current_price = data[symbol]["Close"].iloc[-1]

            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=signal_type,
                    strength=strength,
                    target_weight=target_weight,
                    metadata={
                        **details,
                        "inverse_vol_weight": float(inv_w),
                        "vol_scalar": float(vol_scalar),
                        "strategy_section": "10.4",
                    },
                    stop_loss=(
                        current_price - 3.0 * current_atr
                        if composite > 0
                        else current_price + 3.0 * current_atr
                    ),
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        lookback = max(
            self.config.slow_ma,
            self.config.breakout_window,
            self.config.momentum_lookback,
            self.config.vol_lookback,
        )
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=lookback + 30,
        )

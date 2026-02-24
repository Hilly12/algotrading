"""ETF mean-reversion strategies from '151 Trading Strategies'.

Implements:
- ETFMeanReversion (Section 4.4): Use Internal Bar Strength (IBS) as a
  short-term mean-reversion signal across a universe of ETFs.
  IBS = (Close - Low) / (High - Low). Sell ETFs in the top IBS decile
  (closed near the high -- likely to revert down), buy ETFs in the bottom
  IBS decile (closed near the low -- likely to revert up).
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe

# ---------------------------------------------------------------------------
# Section 4.4 -- ETF Mean Reversion via Internal Bar Strength
# ---------------------------------------------------------------------------


class ETFMeanReversionConfig(Config):
    symbols: list[str]
    long_pct: float = 0.1
    short_pct: float = 0.9
    smoothing_window: int = 1
    min_range_pct: float = 0.001


class ETFMeanReversion(Strategy[ETFMeanReversionConfig]):
    """ETF mean-reversion using Internal Bar Strength (Section 4.4).

    Internal Bar Strength (IBS) measures where the close sits within the
    day's range:

        IBS = (Close - Low) / (High - Low)

    IBS near 1 means the ETF closed near its high (likely overbought
    intraday), and IBS near 0 means it closed near its low (likely oversold).
    The strategy exploits the well-documented tendency of ETFs to mean-revert
    overnight at these extremes:

    - Buy (go long) ETFs in the bottom IBS decile -> expect a bounce tomorrow.
    - Sell (go short) ETFs in the top IBS decile -> expect a pullback tomorrow.
    - Hold for 1 day and rebalance.

    An optional smoothing variant uses the average IBS over the last
    *smoothing_window* days instead of a single day's IBS.

    Parameters
    ----------
    symbols : list[str]
        Universe of ETF tickers.
    long_pct : float
        Bottom percentile threshold for long (mean-reversion buy) (default 0.1).
    short_pct : float
        Top percentile threshold for short (mean-reversion sell) (default 0.9).
    smoothing_window : int
        If > 1, average IBS over this many days (default 1 = single-day IBS).
    min_range_pct : float
        Minimum High-Low range as a fraction of Close to avoid dividing by
        near-zero range on very quiet days (default 0.001).
    """

    name: str = "ETF Mean Reversion IBS (4.4)"
    asset_classes: list[AssetClass] = [AssetClass.ETF]

    @staticmethod
    def _compute_ibs(df: pd.DataFrame) -> pd.Series:
        """Compute Internal Bar Strength for the entire DataFrame."""
        high = df["High"]
        low = df["Low"]
        close = df["Close"]
        hl_range = high - low
        # Avoid division by zero on flat bars
        hl_range = hl_range.replace(0, np.nan)
        ibs = (close - low) / hl_range
        return ibs

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        ibs_scores: dict[str, float] = {}

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.smoothing_window + 1:
                continue

            ibs = self._compute_ibs(df)

            # Filter out days where range is too small relative to price
            close = df["Close"]
            hl_range = df["High"] - df["Low"]
            range_pct = hl_range / close
            ibs[range_pct < self.config.min_range_pct] = np.nan

            if self.config.smoothing_window > 1:
                ibs_val = ibs.iloc[-self.config.smoothing_window :].mean()
            else:
                ibs_val = ibs.iloc[-1]

            if np.isnan(ibs_val):
                continue
            ibs_scores[symbol] = float(ibs_val)

        if len(ibs_scores) < 2:
            return signals

        scores = pd.Series(ibs_scores)
        ranks = scores.rank(pct=True)

        # Low IBS -> long (mean-reversion up), High IBS -> short (mean-reversion down)
        n_long = max(1, int((ranks <= self.config.long_pct).sum()))
        n_short = max(1, int((ranks >= self.config.short_pct).sum()))

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            if pct_rank <= self.config.long_pct:
                # Close near the low -> expect mean reversion up
                strength = float(
                    (self.config.long_pct - pct_rank) / self.config.long_pct
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=1.0 / n_long,
                        metadata={
                            "ibs": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )
            elif pct_rank >= self.config.short_pct:
                # Close near the high -> expect mean reversion down
                strength = float(
                    (pct_rank - self.config.short_pct) / (1.0 - self.config.short_pct)
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=-1.0 / n_short,
                        metadata={
                            "ibs": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.smoothing_window + 10,
        )

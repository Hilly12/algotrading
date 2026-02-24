"""Sector / ETF momentum rotation strategies from '151 Trading Strategies'.

Implements:
- SectorMomentumRotation (Section 4.1): Rank ETFs by cumulative T-month return,
  buy top decile, short bottom decile.
- MAFilteredRotation (Section 4.1.1): Only buy top-ranked ETFs whose price is
  above a moving average of period T'.
- DualMomentumRotation (Section 4.1.2): Apply absolute-momentum filter --
  only enter if broad market index has upward trend; otherwise allocate to
  an uncorrelated safe-haven ETF.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.moving_averages import sma

# ---------------------------------------------------------------------------
# Section 4.1 -- Sector Momentum Rotation
# ---------------------------------------------------------------------------


class SectorMomentumRotationConfig(Config):
    symbols: list[str]
    formation_period: int = 126
    skip_period: int = 0
    long_pct: float = 0.9
    short_pct: float = 0.1


class SectorMomentumRotation(Strategy[SectorMomentumRotationConfig]):
    """Cross-sectional ETF momentum rotation (Section 4.1).

    Rank a universe of sector / thematic ETFs by their cumulative return over
    *formation_period* trading days. Go long the top decile, short the bottom
    decile, rebalance monthly.

    Parameters
    ----------
    symbols : list[str]
        Universe of ETF tickers (e.g. sector SPDRs).
    formation_period : int
        Lookback window in trading days for return calculation (default 126 ~6 months).
    long_pct : float
        Top percentile threshold for long positions (default 0.9, i.e. top decile).
    short_pct : float
        Bottom percentile threshold for short positions (default 0.1).
    skip_period : int
        Number of recent days to skip to avoid short-term reversal (default 0).
    """

    name: str = "Sector Momentum Rotation (4.1)"
    asset_classes: list[AssetClass] = [AssetClass.ETF]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        momentum_scores: dict[str, float] = {}

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if (
                df is None
                or len(df) < self.config.formation_period + self.config.skip_period + 1
            ):
                continue
            close = df["Close"]
            end_idx = (
                len(close) - self.config.skip_period
                if self.config.skip_period > 0
                else len(close)
            )
            start_idx = end_idx - self.config.formation_period
            if start_idx < 0:
                continue
            ret = close.iloc[end_idx - 1] / close.iloc[start_idx] - 1.0
            momentum_scores[symbol] = ret

        if len(momentum_scores) < 2:
            return signals

        scores = pd.Series(momentum_scores)
        ranks = scores.rank(pct=True)

        n_long = max(1, int((ranks >= self.config.long_pct).sum()))
        n_short = max(1, int((ranks <= self.config.short_pct).sum()))

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            if pct_rank >= self.config.long_pct:
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=1.0 / n_long,
                        metadata={
                            "momentum_return": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )
            elif pct_rank <= self.config.short_pct:
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=-1.0 / n_short,
                        metadata={
                            "momentum_return": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.formation_period + self.config.skip_period + 10,
        )


# ---------------------------------------------------------------------------
# Section 4.1.1 -- MA-Filtered Rotation
# ---------------------------------------------------------------------------


class MAFilteredRotationConfig(Config):
    symbols: list[str]
    formation_period: int = 126
    ma_period: int = 200
    long_pct: float = 0.9
    short_pct: float = 0.1
    filter_shorts: bool = False


class MAFilteredRotation(Strategy[MAFilteredRotationConfig]):
    """Moving-average filtered sector rotation (Section 4.1.1).

    Extends the basic momentum rotation with an additional filter: only buy a
    top-ranked ETF if its current price is *above* its simple moving average of
    period *ma_period*. Short signals remain unfiltered (or can optionally
    require price < MA).

    This reduces drawdowns during broad market sell-offs by keeping the
    portfolio in cash when winners are themselves in a downtrend.

    Parameters
    ----------
    symbols : list[str]
        Universe of ETF tickers.
    formation_period : int
        Lookback for cumulative-return ranking (default 126).
    ma_period : int
        Moving-average lookback T' used as trend filter (default 200).
    long_pct / short_pct : float
        Percentile thresholds.
    filter_shorts : bool
        If True, also require price < MA for short signals (default False).
    """

    name: str = "MA-Filtered Sector Rotation (4.1.1)"
    asset_classes: list[AssetClass] = [AssetClass.ETF]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        momentum_scores: dict[str, float] = {}
        above_ma: dict[str, bool] = {}

        for symbol in self.config.symbols:
            df = data.get(symbol)
            needed = max(self.config.formation_period, self.config.ma_period) + 1
            if df is None or len(df) < needed:
                continue
            close = df["Close"]
            ret = close.iloc[-1] / close.iloc[-self.config.formation_period] - 1.0
            momentum_scores[symbol] = ret

            ma_val = sma(close, self.config.ma_period)
            above_ma[symbol] = bool(close.iloc[-1] > ma_val.iloc[-1])

        if len(momentum_scores) < 2:
            return signals

        scores = pd.Series(momentum_scores)
        ranks = scores.rank(pct=True)

        n_long = max(
            1,
            int(
                sum(
                    1
                    for s, r in ranks.items()
                    if r >= self.config.long_pct and above_ma.get(str(s), False)
                )
            ),
        )
        n_short = max(
            1,
            int(
                sum(
                    1
                    for s, r in ranks.items()
                    if r <= self.config.short_pct
                    and (
                        not self.config.filter_shorts or not above_ma.get(str(s), True)
                    )
                )
            ),
        )

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            if pct_rank >= self.config.long_pct:
                if not above_ma.get(symbol, False):
                    # Price below MA -- skip long entry
                    continue
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=1.0 / n_long,
                        metadata={
                            "momentum_return": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                            "above_ma": True,
                        },
                    )
                )
            elif pct_rank <= self.config.short_pct:
                if self.config.filter_shorts and above_ma.get(symbol, True):
                    # Price above MA -- skip short entry when filter enabled
                    continue
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=-1.0 / n_short,
                        metadata={
                            "momentum_return": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                            "above_ma": above_ma.get(symbol, False),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        lookback = max(self.config.formation_period, self.config.ma_period) + 10
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=lookback,
        )


# ---------------------------------------------------------------------------
# Section 4.1.2 -- Dual Momentum
# ---------------------------------------------------------------------------


class DualMomentumRotationConfig(Config):
    symbols: list[str]
    market_symbol: str = "SPY"
    safe_haven_symbol: str = "AGG"
    formation_period: int = 252
    abs_lookback: int = 252
    long_pct: float = 0.9


class DualMomentumRotation(Strategy[DualMomentumRotationConfig]):
    """Dual-momentum rotation (Section 4.1.2).

    Combines *relative* momentum (cross-sectional ranking) with *absolute*
    momentum (broad market trend filter).

    1. Rank ETFs by cumulative return -- select the top decile as candidates.
    2. Check whether the broad market index (e.g. SPY) has a positive
       cumulative return over *abs_lookback* days (absolute momentum).
       - If yes: invest in the top-ranked sector ETFs.
       - If no: rotate entirely into an uncorrelated safe-haven ETF
         (e.g. AGG, TLT, GLD) to avoid being long equities during bear markets.

    Parameters
    ----------
    symbols : list[str]
        Universe of sector ETFs to rank.
    market_symbol : str
        Ticker for the broad market index (default "SPY").
    safe_haven_symbol : str
        Ticker for the uncorrelated safe-haven ETF (default "AGG").
    formation_period : int
        Lookback in trading days for relative momentum ranking (default 252).
    abs_lookback : int
        Lookback in trading days for absolute-momentum filter (default 252).
    long_pct : float
        Top percentile threshold for long positions (default 0.9).
    """

    name: str = "Dual Momentum Rotation (4.1.2)"
    asset_classes: list[AssetClass] = [AssetClass.ETF]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # ------------------------------------------------------------------
        # 1. Absolute momentum check on the broad market
        # ------------------------------------------------------------------
        market_df = data.get(self.config.market_symbol)
        if market_df is None or len(market_df) < self.config.abs_lookback + 1:
            # Cannot evaluate absolute momentum -- stay in safe haven
            return [
                Signal(
                    timestamp=now,
                    symbol=self.config.safe_haven_symbol,
                    signal_type=SignalType.LONG,
                    strength=0.5,
                    target_weight=1.0,
                    metadata={"reason": "insufficient_market_data"},
                )
            ]

        market_close = market_df["Close"]
        market_ret = (
            market_close.iloc[-1] / market_close.iloc[-self.config.abs_lookback] - 1.0
        )
        market_trending_up = market_ret > 0

        # ------------------------------------------------------------------
        # 2. If market is in a downtrend -> safe haven
        # ------------------------------------------------------------------
        if not market_trending_up:
            return [
                Signal(
                    timestamp=now,
                    symbol=self.config.safe_haven_symbol,
                    signal_type=SignalType.LONG,
                    strength=0.8,
                    target_weight=1.0,
                    metadata={
                        "reason": "negative_absolute_momentum",
                        "market_return": float(market_ret),
                    },
                )
            ]

        # ------------------------------------------------------------------
        # 3. Relative momentum ranking among sector ETFs
        # ------------------------------------------------------------------
        momentum_scores: dict[str, float] = {}
        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.formation_period + 1:
                continue
            close = df["Close"]
            ret = close.iloc[-1] / close.iloc[-self.config.formation_period] - 1.0
            momentum_scores[symbol] = ret

        if len(momentum_scores) < 2:
            # Not enough ETFs to rank -- go to safe haven
            return [
                Signal(
                    timestamp=now,
                    symbol=self.config.safe_haven_symbol,
                    signal_type=SignalType.LONG,
                    strength=0.5,
                    target_weight=1.0,
                    metadata={"reason": "insufficient_etf_data"},
                )
            ]

        scores = pd.Series(momentum_scores)
        ranks = scores.rank(pct=True)
        top = ranks[ranks >= self.config.long_pct]
        n_long = max(1, len(top))

        for symbol in top.index:
            symbol = str(symbol)
            pct_rank = float(ranks[symbol])
            strength = float(
                (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
            )
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=min(strength, 1.0),
                    target_weight=1.0 / n_long,
                    metadata={
                        "momentum_return": float(scores[symbol]),
                        "percentile_rank": pct_rank,
                        "market_return": float(market_ret),
                        "market_trending_up": True,
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        all_symbols = list(
            set(
                self.config.symbols
                + [self.config.market_symbol, self.config.safe_haven_symbol]
            )
        )
        lookback = max(self.config.formation_period, self.config.abs_lookback) + 10
        return DataRequirements(
            symbols=all_symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=lookback,
        )

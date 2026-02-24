"""Momentum strategies from '151 Trading Strategies'.

Implements:
- PriceMomentumStrategy (Section 3.1): Rank by cumulative return, long top decile, short bottom.
- EarningsMomentumStrategy (Section 3.2): Rank by Standardized Unexpected Earnings (SUE).
- ResidualMomentumStrategy (Section 3.7): Fama-French regression residuals as momentum signal.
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
# Section 3.1 -- Price Momentum
# ---------------------------------------------------------------------------


class PriceMomentumStrategyConfig(Config):
    symbols: list[str]
    formation_period: int = 252
    skip_period: int = 21
    long_pct: float = 0.9
    short_pct: float = 0.1


class PriceMomentumStrategy(Strategy[PriceMomentumStrategyConfig]):
    """Cross-sectional price momentum (Section 3.1).

    Rank stocks by their cumulative return over a formation period of T months
    (typically 6-12 months), skipping the most recent month (to avoid short-term
    reversal). Go long the top decile and short the bottom decile.

    Parameters
    ----------
    symbols : list[str]
        Universe of stock tickers.
    formation_period : int
        Lookback window in trading days for return calculation (default 252).
    skip_period : int
        Number of recent days to skip to avoid reversal (default 21).
    long_pct : float
        Top percentile threshold for long positions (default 0.9, i.e. top decile).
    short_pct : float
        Bottom percentile threshold for short positions (default 0.1).
    """

    name: str = "Price Momentum (3.1)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Compute cumulative return for each symbol over the formation window,
        # skipping the most recent *skip_period* days.
        momentum_scores: dict[str, float] = {}

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if (
                df is None
                or len(df) < self.config.formation_period + self.config.skip_period
            ):
                continue
            close = df["Close"]
            # Return from T days ago to skip_period days ago
            end_idx = len(close) - self.config.skip_period
            start_idx = end_idx - self.config.formation_period
            if start_idx < 0:
                continue
            ret = close.iloc[end_idx] / close.iloc[start_idx] - 1.0
            momentum_scores[symbol] = ret

        if len(momentum_scores) < 2:
            return signals

        scores = pd.Series(momentum_scores)
        ranks = scores.rank(pct=True)

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            if pct_rank >= self.config.long_pct:
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                weight = 1.0 / max(1, int((ranks >= self.config.long_pct).sum()))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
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
                weight = -1.0 / max(1, int((ranks <= self.config.short_pct).sum()))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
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
# Section 3.2 -- Earnings Momentum
# ---------------------------------------------------------------------------


class EarningsMomentumStrategyConfig(Config):
    symbols: list[str]
    lookback_quarters: int = 8
    long_pct: float = 0.9
    short_pct: float = 0.1
    abnormal_return_window: int = 5


class EarningsMomentumStrategy(Strategy[EarningsMomentumStrategyConfig]):
    """Earnings momentum / Post-earnings-announcement drift (Section 3.2).

    Rank stocks by Standardized Unexpected Earnings (SUE), defined as:
        SUE = (EPS_actual - EPS_expected) / std(EPS_surprise)
    Long the top decile (positive surprise), short the bottom decile.

    The strategy expects fundamental data passed via kwargs:
        kwargs["earnings"] : dict[str, pd.DataFrame] mapping symbol -> DataFrame
            with columns: "actual_eps", "expected_eps", "report_date".

    If no external earnings data is available, the strategy falls back to
    estimating SUE from price reactions around earnings dates (abnormal returns
    on the announcement day serve as a proxy).

    Parameters
    ----------
    symbols : list[str]
        Universe of stock tickers.
    lookback_quarters : int
        Number of quarters of earnings history used to compute surprise std (default 8).
    long_pct / short_pct : float
        Top/bottom percentile thresholds.
    """

    name: str = "Earnings Momentum (3.2)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()
        earnings_data: dict[str, pd.DataFrame] | None = kwargs.get("earnings")

        sue_scores: dict[str, float] = {}

        for symbol in self.config.symbols:
            if earnings_data and symbol in earnings_data:
                edf = earnings_data[symbol]
                if len(edf) < 2:
                    continue
                surprise = edf["actual_eps"] - edf["expected_eps"]
                std_surprise = surprise.rolling(
                    self.config.lookback_quarters, min_periods=2
                ).std()
                latest_std = std_surprise.iloc[-1]
                if latest_std > 0:
                    sue_scores[symbol] = float(surprise.iloc[-1] / latest_std)
                else:
                    sue_scores[symbol] = float(np.sign(surprise.iloc[-1]) * 3.0)
            else:
                # Fallback: proxy SUE from abnormal returns around recent large
                # volume spikes (heuristic for earnings dates).
                df = data.get(symbol)
                if df is None or len(df) < 60:
                    continue
                close = df["Close"]
                volume = df["Volume"]
                rets = close.pct_change()
                vol_zscore = (volume - volume.rolling(60).mean()) / volume.rolling(
                    60
                ).std()
                # Identify potential earnings date: last large volume spike
                spike_mask = vol_zscore > 2.0
                if not spike_mask.any():
                    continue
                last_spike_idx = spike_mask[spike_mask].index[-1]
                loc = df.index.get_loc(last_spike_idx)
                window = self.config.abnormal_return_window
                abnormal_ret = rets.iloc[max(0, loc - window) : loc + window + 1].sum()
                sue_scores[symbol] = float(abnormal_ret)

        if len(sue_scores) < 2:
            return signals

        scores = pd.Series(sue_scores)
        ranks = scores.rank(pct=True)

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            if pct_rank >= self.config.long_pct:
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                weight = 1.0 / max(1, int((ranks >= self.config.long_pct).sum()))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "sue_score": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )
            elif pct_rank <= self.config.short_pct:
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                weight = -1.0 / max(1, int((ranks <= self.config.short_pct).sum()))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "sue_score": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=252,
            need_fundamentals=True,
        )


# ---------------------------------------------------------------------------
# Section 3.7 -- Residual Momentum
# ---------------------------------------------------------------------------


class ResidualMomentumStrategyConfig(Config):
    symbols: list[str]
    formation_period: int = 252
    skip_period: int = 21
    long_pct: float = 0.9
    short_pct: float = 0.1


class ResidualMomentumStrategy(Strategy[ResidualMomentumStrategyConfig]):
    """Residual momentum (Section 3.7).

    Run a Fama-French 3-factor (or 4-factor) regression over the formation
    period for each stock. Rank stocks by the cumulative residual return
    (alpha + epsilon) rather than total return. This strips out systematic
    factor exposures and isolates stock-specific momentum.

    Factor data is passed via kwargs:
        kwargs["factors"] : pd.DataFrame with columns "MKT", "SMB", "HML",
            and optionally "MOM", indexed by date.

    Parameters
    ----------
    symbols : list[str]
        Universe of stock tickers.
    formation_period : int
        Lookback in trading days (default 252).
    skip_period : int
        Skip recent days (default 21).
    long_pct / short_pct : float
        Percentile thresholds for long/short legs.
    """

    name: str = "Residual Momentum (3.7)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        factors: pd.DataFrame | None = kwargs.get("factors")
        if factors is None:
            # Cannot compute residual momentum without factor data.
            # Fall back to computing a simple market-adjusted return.
            # Build equal-weighted market return from the universe.
            all_rets: dict[str, pd.Series] = {}
            for sym in self.config.symbols:
                df = data.get(sym)
                if (
                    df is not None
                    and len(df) > self.config.formation_period + self.config.skip_period
                ):
                    all_rets[sym] = df["Close"].pct_change()
            if not all_rets:
                return signals
            market_ret = pd.DataFrame(all_rets).mean(axis=1)
            factors = pd.DataFrame({"MKT": market_ret})
            # Add placeholder zero factors for SMB/HML
            factors["SMB"] = 0.0
            factors["HML"] = 0.0

        residual_scores: dict[str, float] = {}

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if (
                df is None
                or len(df) < self.config.formation_period + self.config.skip_period
            ):
                continue
            close = df["Close"]
            rets = close.pct_change()

            end_idx = len(rets) - self.config.skip_period
            start_idx = end_idx - self.config.formation_period
            if start_idx < 0:
                continue

            rets_window = rets.iloc[start_idx:end_idx]

            # Align with factor data
            factor_cols = ["MKT", "SMB", "HML"]
            if "MOM" in factors.columns:
                factor_cols.append("MOM")

            aligned_factors = factors[factor_cols].reindex(rets_window.index).dropna()
            aligned_rets = rets_window.reindex(aligned_factors.index).dropna()
            common_idx = aligned_rets.index.intersection(aligned_factors.index)

            if len(common_idx) < 30:
                continue

            result = ols_regression(
                aligned_rets.loc[common_idx], aligned_factors.loc[common_idx]
            )
            residuals = result["residuals"]
            # Cumulative residual return
            cum_resid = float((1 + residuals).prod() - 1)
            residual_scores[symbol] = cum_resid

        if len(residual_scores) < 2:
            return signals

        scores = pd.Series(residual_scores)
        ranks = scores.rank(pct=True)

        for symbol, pct_rank in ranks.items():
            symbol = str(symbol)
            if pct_rank >= self.config.long_pct:
                strength = float(
                    (pct_rank - self.config.long_pct) / (1.0 - self.config.long_pct)
                )
                weight = 1.0 / max(1, int((ranks >= self.config.long_pct).sum()))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "residual_return": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )
            elif pct_rank <= self.config.short_pct:
                strength = float(
                    (self.config.short_pct - pct_rank) / self.config.short_pct
                )
                weight = -1.0 / max(1, int((ranks <= self.config.short_pct).sum()))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=min(strength, 1.0),
                        target_weight=weight,
                        metadata={
                            "residual_return": float(scores[symbol]),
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
            extra={"factors": ["MKT", "SMB", "HML", "MOM"]},
        )

"""Mean-reversion strategies from '151 Trading Strategies'.

Implements:
- MeanReversionSingleCluster (Section 3.9): Group stocks by sector / single
  cluster, trade deviations from the cluster mean.
- MeanReversionMultiCluster (Section 3.9.1): Multiple clustering dimensions
  (sector, industry, size, etc.) with averaging across clusters.
- MeanReversionWeightedRegression (Section 3.10): Weighted-regression approach
  using factor loadings to define fair value, trade residuals.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.core.utils import rolling_zscore
from algotrading.indicators.regression import ols_regression

# ---------------------------------------------------------------------------
# Section 3.9 -- Mean Reversion: Single Cluster
# ---------------------------------------------------------------------------


class MeanReversionSingleClusterConfig(Config):
    symbols: list[str]
    clusters: Any = {}
    lookback: int = 60
    entry_z: float = 2.0
    exit_z: float = 0.5


class MeanReversionSingleCluster(Strategy[MeanReversionSingleClusterConfig]):
    """Mean reversion within a single cluster / sector (Section 3.9).

    For each cluster (e.g. GICS sector), compute the equal-weighted average
    return of its members.  Each stock's deviation from the cluster mean
    return is measured as a rolling z-score.  When the z-score exceeds the
    entry threshold, enter a position betting on reversion.

    Parameters
    ----------
    symbols : list[str]
        Universe of stock tickers.
    clusters : dict[str, list[str]]
        Mapping from cluster label to list of symbols in that cluster.
        If not provided, all symbols are treated as one cluster.
    lookback : int
        Rolling window (days) for z-score computation (default 60).
    entry_z : float
        Z-score magnitude to enter a trade (default 2.0).
    exit_z : float
        Z-score magnitude to exit (default 0.5).
    """

    name: str = "Mean Reversion Single Cluster (3.9)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Build returns DataFrame
        returns: dict[str, pd.Series] = {}
        for sym in self.config.symbols:
            df = data.get(sym)
            if df is not None and len(df) > self.config.lookback:
                returns[sym] = df["Close"].pct_change()
        if not returns:
            return signals

        ret_df = pd.DataFrame(returns)

        for cluster_name, members in self.config.clusters.items():
            active_members = [m for m in members if m in ret_df.columns]
            if len(active_members) < 2:
                continue

            cluster_ret = ret_df[active_members]
            cluster_mean = cluster_ret.mean(axis=1)

            for sym in active_members:
                deviation = cluster_ret[sym] - cluster_mean
                z = rolling_zscore(deviation, self.config.lookback)
                if z.dropna().empty:
                    continue
                current_z = float(z.iloc[-1])

                if np.isnan(current_z):
                    continue

                if abs(current_z) >= self.config.entry_z:
                    sig_type = SignalType.SHORT if current_z > 0 else SignalType.LONG
                    strength = min(abs(current_z) / (self.config.entry_z * 2), 1.0)
                    signals.append(
                        Signal(
                            timestamp=now,
                            symbol=sym,
                            signal_type=sig_type,
                            strength=strength,
                            metadata={"z_score": current_z, "cluster": cluster_name},
                        )
                    )
                elif abs(current_z) <= self.config.exit_z:
                    signals.append(
                        Signal(
                            timestamp=now,
                            symbol=sym,
                            signal_type=SignalType.EXIT,
                            strength=0.0,
                            metadata={"z_score": current_z, "cluster": cluster_name},
                        )
                    )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.lookback + 60,
        )


# ---------------------------------------------------------------------------
# Section 3.9.1 -- Mean Reversion: Multiple Clusters
# ---------------------------------------------------------------------------


class MeanReversionMultiClusterConfig(Config):
    symbols: list[str]
    cluster_sets: list[Any] = []
    lookback: int = 60
    entry_z: float = 1.5
    exit_z: float = 0.5


class MeanReversionMultiCluster(Strategy[MeanReversionMultiClusterConfig]):
    """Mean reversion across multiple cluster dimensions (Section 3.9.1).

    Instead of a single sector grouping, stocks belong to several overlapping
    clusters (e.g. by sector, by market-cap bucket, by volatility bucket).
    The deviation signal for each stock is the average z-score across all
    clusters it belongs to.

    Parameters
    ----------
    symbols : list[str]
        Universe of stock tickers.
    cluster_sets : list[dict[str, list[str]]]
        List of cluster mappings.  Each mapping is a dict of
        cluster-label -> list of symbols.
    lookback : int
        Rolling z-score window (default 60).
    entry_z : float
        Entry threshold on the averaged z-score (default 1.5).
    exit_z : float
        Exit threshold (default 0.5).
    """

    name: str = "Mean Reversion Multi-Cluster (3.9.1)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Build returns
        returns: dict[str, pd.Series] = {}
        for sym in self.config.symbols:
            df = data.get(sym)
            if df is not None and len(df) > self.config.lookback:
                returns[sym] = df["Close"].pct_change()
        if not returns:
            return signals

        ret_df = pd.DataFrame(returns)

        # Accumulate z-scores for each symbol across all cluster sets
        z_accum: dict[str, list[float]] = {s: [] for s in self.config.symbols}

        for cluster_map in self.config.cluster_sets:
            for cluster_name, members in cluster_map.items():
                active = [m for m in members if m in ret_df.columns]
                if len(active) < 2:
                    continue
                cluster_mean = ret_df[active].mean(axis=1)
                for sym in active:
                    deviation = ret_df[sym] - cluster_mean
                    z = rolling_zscore(deviation, self.config.lookback)
                    if z.dropna().empty:
                        continue
                    val = float(z.iloc[-1])
                    if not np.isnan(val):
                        z_accum[sym].append(val)

        for sym in self.config.symbols:
            if not z_accum[sym]:
                continue
            avg_z = float(np.mean(z_accum[sym]))

            if abs(avg_z) >= self.config.entry_z:
                sig_type = SignalType.SHORT if avg_z > 0 else SignalType.LONG
                strength = min(abs(avg_z) / (self.config.entry_z * 2), 1.0)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=sym,
                        signal_type=sig_type,
                        strength=strength,
                        metadata={
                            "avg_z_score": avg_z,
                            "n_clusters": len(z_accum[sym]),
                        },
                    )
                )
            elif abs(avg_z) <= self.config.exit_z:
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=sym,
                        signal_type=SignalType.EXIT,
                        strength=0.0,
                        metadata={
                            "avg_z_score": avg_z,
                            "n_clusters": len(z_accum[sym]),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.lookback + 60,
        )


# ---------------------------------------------------------------------------
# Section 3.10 -- Mean Reversion: Weighted Regression
# ---------------------------------------------------------------------------


class MeanReversionWeightedRegressionConfig(Config):
    symbols: list[str]
    factors: Any = None
    n_pca_factors: int = 5
    regression_window: int = 120
    zscore_window: int = 60
    entry_z: float = 2.0
    exit_z: float = 0.5


class MeanReversionWeightedRegression(Strategy[MeanReversionWeightedRegressionConfig]):
    """Mean reversion using a weighted regression / factor model (Section 3.10).

    For each stock, regress its returns against factor returns (e.g.
    sector ETFs, PCA factors, or Fama-French factors) to estimate a
    fair-value return.  The residual (actual minus predicted) is the
    mispricing signal.  Enter when the cumulative residual z-score
    exceeds the threshold.

    The loadings matrix B is estimated via rolling OLS:
        r_i = alpha_i + B_i * F + epsilon_i
    The mispricing signal is the rolling z-score of epsilon_i.

    Parameters
    ----------
    symbols : list[str]
    factors : list[str] | None
        Factor names expected in kwargs["factor_returns"] DataFrame.
        If None, PCA factors are extracted from the universe returns.
    n_pca_factors : int
        Number of PCA factors to extract if no explicit factors given (default 5).
    regression_window : int
        OLS rolling window (default 120).
    zscore_window : int
        Z-score window on the residuals (default 60).
    entry_z : float
        Entry threshold (default 2.0).
    exit_z : float
        Exit threshold (default 0.5).
    """

    name: str = "Mean Reversion Weighted Regression (3.10)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Build returns matrix
        rets_dict: dict[str, pd.Series] = {}
        for sym in self.config.symbols:
            df = data.get(sym)
            if df is not None and len(df) > self.config.regression_window:
                rets_dict[sym] = df["Close"].pct_change()
        if len(rets_dict) < 3:
            return signals

        ret_df = pd.DataFrame(rets_dict).dropna()

        # Get or build factor returns
        factor_ret: pd.DataFrame | None = kwargs.get("factor_returns")

        if factor_ret is None or factor_ret.empty:
            # Extract PCA factors from universe returns
            from algotrading.indicators.regression import pca_risk_factors

            n_factors = min(self.config.n_pca_factors, len(ret_df.columns) - 1)
            if n_factors < 1:
                return signals
            factors_df, eigenvalues, loadings = pca_risk_factors(ret_df, n_factors)
            if factors_df.empty:
                return signals
            factor_ret = factors_df

        # Align
        common_idx = ret_df.index.intersection(factor_ret.index)
        if len(common_idx) < self.config.regression_window:
            return signals

        ret_df = ret_df.loc[common_idx]
        factor_ret = factor_ret.loc[common_idx]

        for sym in rets_dict:
            if sym not in ret_df.columns:
                continue

            y = ret_df[sym]

            # Use the most recent regression_window for the regression
            y_window = y.iloc[-self.config.regression_window :]
            f_window = factor_ret.iloc[-self.config.regression_window :]

            result = ols_regression(y_window, f_window)
            residuals = result["residuals"]

            if residuals.empty or len(residuals) < self.config.zscore_window:
                continue

            z = rolling_zscore(residuals, self.config.zscore_window)
            if z.dropna().empty:
                continue
            current_z = float(z.iloc[-1])

            if np.isnan(current_z):
                continue

            if abs(current_z) >= self.config.entry_z:
                # Residual is positive => stock overvalued => short
                sig_type = SignalType.SHORT if current_z > 0 else SignalType.LONG
                strength = min(abs(current_z) / (self.config.entry_z * 2), 1.0)
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=sym,
                        signal_type=sig_type,
                        strength=strength,
                        metadata={
                            "residual_z": current_z,
                            "r_squared": result["r_squared"],
                            "alpha": result["alpha"],
                        },
                    )
                )
            elif abs(current_z) <= self.config.exit_z:
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=sym,
                        signal_type=SignalType.EXIT,
                        strength=0.0,
                        metadata={"residual_z": current_z},
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.regression_window
            + self.config.zscore_window
            + 30,
        )

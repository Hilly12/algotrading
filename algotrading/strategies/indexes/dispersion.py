"""Dispersion trading strategies from '151 Trading Strategies'.

Implements:
- DispersionTrading (Section 6.3): Long individual stock straddles,
  short the index straddle. Profits when realized correlation among
  constituents is lower than implied by the index option market.
- SubsetDispersion (Section 6.3.1): Uses PCA / statistical risk model
  to select a smaller subset of stocks that replicates the index risk
  profile, reducing the number of legs and transaction costs.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.regression import effective_rank, pca_risk_factors
from algotrading.indicators.volatility import historical_volatility

# ---------------------------------------------------------------------------
# Section 6.3 -- Dispersion Trading
# ---------------------------------------------------------------------------


class DispersionTradingConfig(Config):
    symbols: list[str]
    index_symbol: str = "SPY"
    weights: Any = None
    vol_lookback: int = 63
    correlation_lookback: int = 63
    dispersion_threshold: float = 1.05
    index_straddle_weight: float = 1.0


class DispersionTrading(Strategy[DispersionTradingConfig]):
    """Dispersion trading (Section 6.3).

    Dispersion trading exploits the difference between the implied
    volatility of an index option and the implied volatilities of its
    constituent stocks. Index implied vol tends to be higher than the
    theoretical vol implied by the weighted constituent vols because
    of the demand for index hedging (the "correlation risk premium").

    Theoretical index variance from constituents:
        sigma_index^2 = sum_i sum_j  w_i * w_j * rho_ij * sigma_i * sigma_j

    When index implied vol > theoretical vol from constituents:
    - Short the index straddle (sell expensive correlation).
    - Long individual constituent straddles (buy cheap individual vol).

    The strategy receives:
    - Index OHLCV data and implied volatility via data/kwargs.
    - Constituent OHLCV data and implied volatilities.
    - Constituent weights in the index.

    Parameters
    ----------
    symbols : list[str]
        Index constituents (stocks).
    index_symbol : str
        Ticker for the index ETF or index itself (e.g. "SPX", "SPY").
    weights : dict[str, float] | None
        Constituent weights. If None, use equal weights.
    vol_lookback : int
        Lookback for realized vol calculation (default 63).
    correlation_lookback : int
        Lookback for realized correlation estimation (default 63).
    dispersion_threshold : float
        Minimum implied-vs-theoretical vol ratio to trade (default 1.05).
    index_straddle_weight : float
        Notional weight for the short index straddle leg (default 1.0).
    """

    name: str = "Dispersion Trading (6.3)"
    asset_classes: list[AssetClass] = [AssetClass.INDEX, AssetClass.OPTION]

    def _compute_theoretical_index_vol(
        self,
        constituent_vols: dict[str, float],
        correlation_matrix: pd.DataFrame,
    ) -> float:
        """Compute theoretical index vol from constituent vols and correlations.

        sigma_I^2 = sum_i sum_j w_i * w_j * rho_ij * sigma_i * sigma_j
        """
        symbols = [
            s
            for s in self.config.symbols
            if s in constituent_vols and s in correlation_matrix.columns
        ]
        if len(symbols) < 2:
            return 0.0

        n = len(symbols)
        var = 0.0
        for i in range(n):
            si = symbols[i]
            wi = self.config.weights.get(si, 0.0)
            vol_i = constituent_vols[si]
            for j in range(n):
                sj = symbols[j]
                wj = self.config.weights.get(sj, 0.0)
                vol_j = constituent_vols[sj]
                rho = correlation_matrix.loc[si, sj] if si != sj else 1.0
                var += wi * wj * rho * vol_i * vol_j

        return float(np.sqrt(max(var, 0.0)))

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # ------------------------------------------------------------------
        # Compute realized vols and correlations from constituent data
        # ------------------------------------------------------------------
        constituent_returns: dict[str, pd.Series] = {}
        constituent_vols: dict[str, float] = {}

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.vol_lookback + 1:
                continue
            close = df["Close"]
            rets = close.pct_change().dropna()
            constituent_returns[symbol] = rets.iloc[-self.config.vol_lookback :]

            vol = historical_volatility(close, window=self.config.vol_lookback)
            latest_vol = vol.iloc[-1]
            if not np.isnan(latest_vol):
                constituent_vols[symbol] = float(latest_vol)

        if len(constituent_vols) < 2:
            return signals

        # Use implied vols if provided, otherwise fall back to realized
        implied_vols: dict[str, float] = kwargs.get("implied_vols", {})
        stock_vols = {
            s: implied_vols.get(s, constituent_vols.get(s, 0.0))
            for s in constituent_vols
        }

        # Correlation matrix from realized returns
        ret_df = pd.DataFrame(constituent_returns).dropna()
        if len(ret_df) < 20:
            return signals
        corr_matrix = ret_df.corr()

        # ------------------------------------------------------------------
        # Theoretical index vol from constituents
        # ------------------------------------------------------------------
        theoretical_vol = self._compute_theoretical_index_vol(stock_vols, corr_matrix)
        if theoretical_vol <= 0:
            return signals

        # ------------------------------------------------------------------
        # Index implied / realized vol
        # ------------------------------------------------------------------
        index_implied_vol: float | None = kwargs.get("index_implied_vol")
        if index_implied_vol is None:
            # Fall back to realized index vol
            index_df = data.get(self.config.index_symbol)
            if index_df is None or len(index_df) < self.config.vol_lookback + 1:
                return signals
            vol_series = historical_volatility(
                index_df["Close"], window=self.config.vol_lookback
            )
            index_implied_vol = float(vol_series.iloc[-1])
            if np.isnan(index_implied_vol):
                return signals

        # ------------------------------------------------------------------
        # Dispersion signal: is index vol expensive vs theoretical?
        # ------------------------------------------------------------------
        vol_ratio = index_implied_vol / theoretical_vol
        if vol_ratio < self.config.dispersion_threshold:
            return signals

        strength = min(1.0, (vol_ratio - 1.0) * 5.0)

        # Short index straddle
        signals.append(
            Signal(
                timestamp=now,
                symbol=self.config.index_symbol,
                signal_type=SignalType.SHORT,
                strength=strength,
                target_weight=-self.config.index_straddle_weight,
                metadata={
                    "index_implied_vol": float(index_implied_vol),
                    "theoretical_vol": float(theoretical_vol),
                    "vol_ratio": float(vol_ratio),
                    "trade_type": "short_index_straddle",
                    "avg_correlation": float(
                        corr_matrix.values[
                            np.triu_indices_from(corr_matrix, k=1)
                        ].mean()
                    ),
                },
            )
        )

        # Long individual constituent straddles weighted by index weight
        active_symbols = [s for s in self.config.symbols if s in constituent_vols]
        for symbol in active_symbols:
            w = self.config.weights.get(symbol, 0.0)
            if w <= 0:
                continue
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    target_weight=w * self.config.index_straddle_weight,
                    metadata={
                        "constituent_vol": float(stock_vols.get(symbol, 0.0)),
                        "index_weight": float(w),
                        "trade_type": "long_constituent_straddle",
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        all_symbols = list(set(self.config.symbols + [self.config.index_symbol]))
        lookback = max(self.config.vol_lookback, self.config.correlation_lookback) + 10
        return DataRequirements(
            symbols=all_symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=lookback,
            need_options_chain=True,
        )


# ---------------------------------------------------------------------------
# Section 6.3.1 -- Subset Dispersion (PCA-based)
# ---------------------------------------------------------------------------


class SubsetDispersionConfig(Config):
    symbols: list[str]
    index_symbol: str = "SPY"
    n_subset: int = 20
    n_factors: int = 5
    vol_lookback: int = 63
    dispersion_threshold: float = 1.05
    index_straddle_weight: float = 1.0


class SubsetDispersion(Strategy[SubsetDispersionConfig]):
    """Subset dispersion trading using PCA (Section 6.3.1).

    Full dispersion trading requires straddles on every index constituent,
    which is expensive in transaction costs and capital. This variant uses
    PCA (or a statistical risk model) to identify a small subset of stocks
    whose combined risk profile closely replicates the full index.

    Steps:
    1. Run PCA on constituent return covariance to extract principal
       components and loadings.
    2. Select the *n_subset* stocks with the highest total loadings
       (i.e. those that span the most factor variance).
    3. Run the dispersion trade using only this subset, with adjusted
       weights to match the index factor exposure.

    Parameters
    ----------
    symbols : list[str]
        Full set of index constituents.
    index_symbol : str
        Ticker for the index (default "SPY").
    n_subset : int
        Number of stocks to include in the subset portfolio (default 20).
    n_factors : int
        Number of PCA factors to extract (default 5).
    vol_lookback : int
        Lookback for vol and PCA (default 63).
    dispersion_threshold : float
        Minimum vol ratio to trade (default 1.05).
    index_straddle_weight : float
        Notional weight for the short index straddle (default 1.0).
    """

    name: str = "Subset Dispersion PCA (6.3.1)"
    asset_classes: list[AssetClass] = [AssetClass.INDEX, AssetClass.OPTION]

    def _select_subset(self, returns_df: pd.DataFrame) -> list[str]:
        """Use PCA to select the most representative subset of stocks."""
        factors, eigenvalues, loadings = pca_risk_factors(
            returns_df, n_factors=self.config.n_factors
        )
        if loadings.size == 0:
            # PCA failed -- return all symbols
            return returns_df.columns.tolist()[: self.config.n_subset]

        # Score each stock by the sum of absolute loadings across all factors
        # (higher score = spans more variance)
        loading_scores = np.abs(loadings).sum(axis=1)
        stock_scores = pd.Series(loading_scores, index=returns_df.columns)
        selected = stock_scores.nlargest(self.config.n_subset).index.tolist()
        return selected

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Build return matrix for PCA
        constituent_returns: dict[str, pd.Series] = {}
        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.vol_lookback + 1:
                continue
            close = df["Close"]
            rets = close.pct_change().dropna()
            constituent_returns[symbol] = rets.iloc[-self.config.vol_lookback :]

        if len(constituent_returns) < self.config.n_subset:
            return signals

        returns_df = pd.DataFrame(constituent_returns).dropna()
        if len(returns_df) < 30:
            return signals

        # ------------------------------------------------------------------
        # Select subset via PCA
        # ------------------------------------------------------------------
        subset_symbols = self._select_subset(returns_df)
        n = len(subset_symbols)
        if n < 2:
            return signals

        # Equal weight within the subset
        subset_weights = {s: 1.0 / n for s in subset_symbols}

        # Compute subset constituent vols
        subset_vols: dict[str, float] = {}
        for symbol in subset_symbols:
            df = data.get(symbol)
            if df is None:
                continue
            vol = historical_volatility(df["Close"], window=self.config.vol_lookback)
            v = vol.iloc[-1]
            if not np.isnan(v):
                subset_vols[symbol] = float(v)

        # Use implied vols if provided
        implied_vols: dict[str, float] = kwargs.get("implied_vols", {})
        stock_vols = {
            s: implied_vols.get(s, subset_vols.get(s, 0.0))
            for s in subset_symbols
            if s in subset_vols
        }

        if len(stock_vols) < 2:
            return signals

        # Correlation matrix for subset
        subset_ret_df = returns_df[list(stock_vols.keys())]
        corr_matrix = subset_ret_df.corr()

        # Theoretical vol from subset
        var = 0.0
        syms = list(stock_vols.keys())
        for i, si in enumerate(syms):
            wi = subset_weights.get(si, 0.0)
            for j, sj in enumerate(syms):
                wj = subset_weights.get(sj, 0.0)
                rho = corr_matrix.loc[si, sj] if si != sj else 1.0
                var += wi * wj * rho * stock_vols[si] * stock_vols[sj]
        theoretical_vol = float(np.sqrt(max(var, 0.0)))
        if theoretical_vol <= 0:
            return signals

        # Index vol
        index_implied_vol: float | None = kwargs.get("index_implied_vol")
        if index_implied_vol is None:
            index_df = data.get(self.config.index_symbol)
            if index_df is None or len(index_df) < self.config.vol_lookback + 1:
                return signals
            vol_series = historical_volatility(
                index_df["Close"], window=self.config.vol_lookback
            )
            index_implied_vol = float(vol_series.iloc[-1])
            if np.isnan(index_implied_vol):
                return signals

        vol_ratio = index_implied_vol / theoretical_vol
        if vol_ratio < self.config.dispersion_threshold:
            return signals

        strength = min(1.0, (vol_ratio - 1.0) * 5.0)

        # Compute effective rank for metadata
        _, eigenvalues, _ = pca_risk_factors(
            returns_df, n_factors=min(self.config.n_factors, len(returns_df.columns))
        )
        eff_rank = effective_rank(eigenvalues) if len(eigenvalues) > 0 else 0

        # Short index straddle
        signals.append(
            Signal(
                timestamp=now,
                symbol=self.config.index_symbol,
                signal_type=SignalType.SHORT,
                strength=strength,
                target_weight=-self.config.index_straddle_weight,
                metadata={
                    "index_implied_vol": float(index_implied_vol),
                    "theoretical_vol": float(theoretical_vol),
                    "vol_ratio": float(vol_ratio),
                    "n_subset": len(subset_symbols),
                    "effective_rank": eff_rank,
                    "trade_type": "short_index_straddle",
                },
            )
        )

        # Long subset constituent straddles
        for symbol in subset_symbols:
            if symbol not in stock_vols:
                continue
            w = subset_weights.get(symbol, 0.0)
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    target_weight=w * self.config.index_straddle_weight,
                    metadata={
                        "constituent_vol": float(stock_vols[symbol]),
                        "subset_weight": float(w),
                        "trade_type": "long_subset_straddle",
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        all_symbols = list(set(self.config.symbols + [self.config.index_symbol]))
        return DataRequirements(
            symbols=all_symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.vol_lookback + 10,
            need_options_chain=True,
        )

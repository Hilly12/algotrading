"""Alpha and R-squared based ETF rotation strategies from '151 Trading Strategies'.

Implements:
- AlphaRotation (Section 4.2): Replace cumulative-return ranking with
  Jensen's alpha from a Fama-French 3-factor regression, then go long
  the top decile (highest alpha) and short the bottom decile.
- RSquaredRotation (Section 4.3): Sort ETFs by the R-squared of a
  factor regression. Buy ETFs with low R-squared and high alpha
  (unique return not explained by factors), sell ETFs with high R-squared
  and low alpha.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.regression import fama_french_regression

# ---------------------------------------------------------------------------
# Section 4.2 -- Alpha Rotation
# ---------------------------------------------------------------------------


class AlphaRotationConfig(Config):
    symbols: list[str]
    formation_period: int = 252
    long_pct: float = 0.9
    short_pct: float = 0.1
    annualize: bool = True


class AlphaRotation(Strategy[AlphaRotationConfig]):
    """Alpha-based ETF rotation (Section 4.2).

    Instead of ranking ETFs by raw cumulative return (which captures both
    systematic and idiosyncratic components), this strategy ranks by
    Jensen's alpha from a Fama-French 3-factor regression over the
    formation period. Alpha measures the portion of return not explained
    by exposure to market, size, and value factors.

    Factor data (MKT, SMB, HML) must be provided in kwargs["factors"] as
    a pd.DataFrame. If unavailable, the strategy falls back to computing
    alpha relative to an equal-weighted market proxy built from the
    universe itself.

    Parameters
    ----------
    symbols : list[str]
        Universe of ETF tickers.
    formation_period : int
        Lookback window in trading days for the regression (default 252).
    long_pct : float
        Top percentile threshold for long positions (default 0.9).
    short_pct : float
        Bottom percentile threshold for short positions (default 0.1).
    annualize : bool
        If True, annualize alpha before ranking (default True).
    """

    name: str = "Alpha Rotation (4.2)"
    asset_classes: list[AssetClass] = [AssetClass.ETF]

    # ----- helpers --------------------------------------------------------

    def _build_returns(self, data: dict[str, pd.DataFrame]) -> dict[str, pd.Series]:
        """Compute daily returns for each symbol with enough history."""
        returns: dict[str, pd.Series] = {}
        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.formation_period + 1:
                continue
            close = df["Close"]
            rets = close.pct_change().iloc[-self.config.formation_period :]
            returns[symbol] = rets
        return returns

    def _get_factors(
        self, returns: dict[str, pd.Series], kwargs: dict[str, Any]
    ) -> pd.DataFrame:
        """Return factor DataFrame; build a proxy if not provided."""
        factors: pd.DataFrame | None = kwargs.get("factors")
        if factors is not None and {"MKT", "SMB", "HML"}.issubset(factors.columns):
            return factors

        # Build equal-weighted market proxy
        ret_df = pd.DataFrame(returns)
        mkt = ret_df.mean(axis=1)
        factors = pd.DataFrame({"MKT": mkt, "SMB": 0.0, "HML": 0.0}, index=mkt.index)
        return factors

    # ----- strategy logic -------------------------------------------------

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        returns = self._build_returns(data)
        if len(returns) < 2:
            return signals

        factors = self._get_factors(returns, kwargs)

        alpha_scores: dict[str, float] = {}

        for symbol, rets in returns.items():
            symbol = str(symbol)
            aligned_factors = factors.reindex(rets.index).dropna()
            aligned_rets = rets.reindex(aligned_factors.index).dropna()
            common = aligned_rets.index.intersection(aligned_factors.index)

            if len(common) < 30:
                continue

            result = fama_french_regression(
                aligned_rets.loc[common],
                aligned_factors.loc[common, "MKT"],
                aligned_factors.loc[common, "SMB"],
                aligned_factors.loc[common, "HML"],
                mom=aligned_factors.loc[common, "MOM"]
                if "MOM" in aligned_factors.columns
                else None,
            )
            alpha = result["alpha"]
            # Annualize daily alpha: (1 + daily)^252 - 1
            if self.config.annualize:
                alpha = (1 + alpha) ** 252 - 1

            alpha_scores[symbol] = float(alpha)

        if len(alpha_scores) < 2:
            return signals

        scores = pd.Series(alpha_scores)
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
                            "alpha": float(scores[symbol]),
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
                            "alpha": float(scores[symbol]),
                            "percentile_rank": float(pct_rank),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.formation_period + 10,
            extra={"factors": ["MKT", "SMB", "HML"]},
        )


# ---------------------------------------------------------------------------
# Section 4.3 -- R-Squared Rotation
# ---------------------------------------------------------------------------


class RSquaredRotationConfig(Config):
    symbols: list[str]
    formation_period: int = 252
    alpha_long_pct: float = 0.7
    alpha_short_pct: float = 0.3
    r2_low_pct: float = 0.3
    r2_high_pct: float = 0.7


class RSquaredRotation(Strategy[RSquaredRotationConfig]):
    """R-squared based rotation (Section 4.3).

    Run a factor regression for each ETF and record both alpha and R-squared.
    Classify ETFs into a 2x2 matrix:

        High alpha + Low R^2  -> BUY  (unique, unexplained positive returns)
        Low alpha  + High R^2 -> SELL (factor-driven, negative alpha)
        Other                 -> SKIP

    Intuition: An ETF with low R-squared has returns largely unexplained by
    common factors. If that ETF *also* has high alpha, it suggests a persistent
    idiosyncratic edge. Conversely, high R-squared + low alpha means the ETF
    merely replicates factors and does so poorly.

    Parameters
    ----------
    symbols : list[str]
        Universe of ETF tickers.
    formation_period : int
        Lookback for factor regression (default 252).
    alpha_long_pct : float
        Minimum alpha percentile to qualify for long (default 0.7).
    alpha_short_pct : float
        Maximum alpha percentile to qualify for short (default 0.3).
    r2_low_pct : float
        Maximum R^2 percentile for "low R^2" bucket (default 0.3).
    r2_high_pct : float
        Minimum R^2 percentile for "high R^2" bucket (default 0.7).
    """

    name: str = "R-Squared Rotation (4.3)"
    asset_classes: list[AssetClass] = [AssetClass.ETF]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Build factor matrix (reuse logic from AlphaRotation)
        all_rets: dict[str, pd.Series] = {}
        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.formation_period + 1:
                continue
            close = df["Close"]
            all_rets[symbol] = close.pct_change().iloc[-self.config.formation_period :]

        if len(all_rets) < 2:
            return signals

        factors: pd.DataFrame | None = kwargs.get("factors")
        if factors is None or not {"MKT", "SMB", "HML"}.issubset(factors.columns):
            ret_df = pd.DataFrame(all_rets)
            mkt = ret_df.mean(axis=1)
            factors = pd.DataFrame(
                {"MKT": mkt, "SMB": 0.0, "HML": 0.0}, index=mkt.index
            )

        alpha_map: dict[str, float] = {}
        r2_map: dict[str, float] = {}

        for symbol, rets in all_rets.items():
            symbol = str(symbol)
            aligned_factors = factors.reindex(rets.index).dropna()
            aligned_rets = rets.reindex(aligned_factors.index).dropna()
            common = aligned_rets.index.intersection(aligned_factors.index)
            if len(common) < 30:
                continue

            result = fama_french_regression(
                aligned_rets.loc[common],
                aligned_factors.loc[common, "MKT"],
                aligned_factors.loc[common, "SMB"],
                aligned_factors.loc[common, "HML"],
                mom=aligned_factors.loc[common, "MOM"]
                if "MOM" in aligned_factors.columns
                else None,
            )
            alpha_map[symbol] = float(result["alpha"])
            r2_map[symbol] = float(result["r_squared"])

        if len(alpha_map) < 2:
            return signals

        alphas = pd.Series(alpha_map)
        r2s = pd.Series(r2_map)
        alpha_ranks = alphas.rank(pct=True)
        r2_ranks = r2s.rank(pct=True)

        long_candidates = [
            str(s)
            for s in alphas.index
            if alpha_ranks[s] >= self.config.alpha_long_pct
            and r2_ranks[s] <= self.config.r2_low_pct
        ]
        short_candidates = [
            str(s)
            for s in alphas.index
            if alpha_ranks[s] <= self.config.alpha_short_pct
            and r2_ranks[s] >= self.config.r2_high_pct
        ]

        n_long = max(1, len(long_candidates))
        n_short = max(1, len(short_candidates))

        for symbol in long_candidates:
            strength = float(alpha_ranks[symbol])
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=min(strength, 1.0),
                    target_weight=1.0 / n_long,
                    metadata={
                        "alpha": float(alphas[symbol]),
                        "r_squared": float(r2s[symbol]),
                        "alpha_rank": float(alpha_ranks[symbol]),
                        "r2_rank": float(r2_ranks[symbol]),
                    },
                )
            )

        for symbol in short_candidates:
            strength = float(1.0 - alpha_ranks[symbol])
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.SHORT,
                    strength=min(strength, 1.0),
                    target_weight=-1.0 / n_short,
                    metadata={
                        "alpha": float(alphas[symbol]),
                        "r_squared": float(r2s[symbol]),
                        "alpha_rank": float(alpha_ranks[symbol]),
                        "r2_rank": float(r2_ranks[symbol]),
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.formation_period + 10,
            extra={"factors": ["MKT", "SMB", "HML"]},
        )

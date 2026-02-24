"""Cash Market strategies: REPO and Liquidity Management (Sections 17.3-17.4).

Implements:
- REPOStrategy (17.4): Exploit rate differentials in the repo/reverse repo
  market.  Lend cash via reverse repo when repo rates are attractive, or
  borrow via repo when financing is cheap.
- LiquidityManagementStrategy (17.3): Manage cash holdings to optimize
  return while maintaining required liquidity buffers.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class REPOStrategyConfig(Config):
    symbols: list[str]
    min_spread_bps: float = 5.0
    max_tenor_days: int = 30
    target_cash_pct: float = 0.10


class REPOStrategy(Strategy[REPOStrategyConfig]):
    """REPO/Reverse Repo Strategy (Section 17.4).

    Trade based on differentials between repo rates, reverse repo rates,
    and benchmark rates (e.g., Fed Funds, SOFR).

    - When repo rate > benchmark: lend cash via reverse repo (earn the premium).
    - When repo rate < benchmark - threshold: borrow via repo to invest in
      higher-yielding short-term instruments.

    The strategy also monitors special repo rates for on-the-run Treasuries
    (which trade "special" = below general collateral rate), indicating high
    demand for specific securities.

    Data expectations:
        kwargs["repo_data"]: dict with:
            "general_collateral_rate" (float): GC repo rate.
            "reverse_repo_rate" (float): RRP rate (Fed facility).
            "fed_funds_rate" (float): effective Fed Funds rate.
            "sofr" (float): SOFR rate.
            "special_rates" (dict[str, float]): symbol -> special repo rate.

    Parameters
    ----------
    symbols : list[str]
        Symbols for collateral or money market instruments.
    min_spread_bps : float
        Minimum rate spread to trigger trade (default 5.0 bps).
    max_tenor_days : int
        Maximum repo tenor to consider (default 30).
    target_cash_pct : float
        Target cash reserve percentage (default 0.10 = 10%).
    """

    name: str = "REPO Strategy (17.4)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        repo_data: dict[str, Any] | None = kwargs.get("repo_data")
        if not repo_data:
            return signals

        gc_rate = repo_data.get("general_collateral_rate")
        rrp_rate = repo_data.get("reverse_repo_rate")
        fed_funds = repo_data.get("fed_funds_rate")
        sofr = repo_data.get("sofr")
        special_rates: dict[str, float] = repo_data.get("special_rates", {})

        benchmark = sofr if sofr is not None else fed_funds
        if benchmark is None or gc_rate is None:
            return signals

        # Strategy 1: GC repo vs. benchmark arbitrage
        spread_bps = (gc_rate - benchmark) * 10000
        min_spread = self.config.min_spread_bps

        if spread_bps > min_spread:
            # Repo rate premium: lend cash at GC rate (reverse repo)
            strength = float(min(spread_bps / 20.0, 1.0))
            signals.append(
                Signal(
                    timestamp=now,
                    symbol="GC_REPO",
                    signal_type=SignalType.LONG,  # "Long" = lend cash
                    strength=strength,
                    metadata={
                        "strategy": "reverse_repo_lending",
                        "gc_rate": float(gc_rate),
                        "benchmark": float(benchmark),
                        "spread_bps": float(spread_bps),
                    },
                )
            )
        elif spread_bps < -min_spread:
            # GC below benchmark: borrow via repo, invest at benchmark
            strength = float(min(abs(spread_bps) / 20.0, 1.0))
            signals.append(
                Signal(
                    timestamp=now,
                    symbol="GC_REPO",
                    signal_type=SignalType.SHORT,  # "Short" = borrow via repo
                    strength=strength,
                    metadata={
                        "strategy": "repo_borrowing",
                        "gc_rate": float(gc_rate),
                        "benchmark": float(benchmark),
                        "spread_bps": float(spread_bps),
                    },
                )
            )

        # Strategy 2: RRP facility vs. alternative overnight rates
        if rrp_rate is not None:
            rrp_spread = (rrp_rate - benchmark) * 10000
            if rrp_spread > min_spread:
                strength = float(min(rrp_spread / 15.0, 1.0))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol="RRP_FACILITY",
                        signal_type=SignalType.LONG,
                        strength=strength,
                        metadata={
                            "strategy": "rrp_facility",
                            "rrp_rate": float(rrp_rate),
                            "benchmark": float(benchmark),
                            "spread_bps": float(rrp_spread),
                        },
                    )
                )

        # Strategy 3: Special repo opportunities
        for symbol in self.config.symbols:
            special_rate = special_rates.get(symbol)
            if special_rate is None:
                continue

            # "Special" rate is below GC -- holder of the security can lend it
            # at a financing advantage
            specialness = (gc_rate - special_rate) * 10000
            if specialness > min_spread:
                strength = float(min(specialness / 30.0, 1.0))
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        metadata={
                            "strategy": "special_repo",
                            "special_rate": float(special_rate),
                            "gc_rate": float(gc_rate),
                            "specialness_bps": float(specialness),
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"repo_data": True},
        )


class LiquidityManagementStrategyConfig(Config):
    symbols: list[str]
    min_cash_reserve: float = 0.20
    max_single_exposure: float = 0.30
    credit_quality_min: float = 4.0


class LiquidityManagementStrategy(Strategy[LiquidityManagementStrategyConfig]):
    """Liquidity Management (Section 17.3).

    Optimize cash allocation across short-term instruments (T-bills, money
    market funds, overnight deposits, CP) to maximize return while
    maintaining required liquidity reserves.

    The strategy considers:
    - Yield across instruments.
    - Maturity/liquidity profile.
    - Credit quality.
    - Minimum cash reserve requirement.

    Parameters
    ----------
    symbols : list[str]
        Short-term instrument symbols.
    min_cash_reserve : float
        Minimum fraction to keep in overnight/demand deposits (default 0.20).
    max_single_exposure : float
        Maximum allocation to any single instrument (default 0.30).
    credit_quality_min : float
        Minimum credit quality score (1=best, 10=worst) to consider (default 4).
    """

    name: str = "Liquidity Management (17.3)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Instrument data: kwargs["instrument_data"] = dict[str, dict]
        # with "yield", "maturity_days", "credit_quality", "liquidity_score"
        instrument_data: dict[str, dict] | None = kwargs.get("instrument_data")
        if not instrument_data:
            return signals

        # Score each instrument: yield adjusted for liquidity and credit
        scores: dict[str, float] = {}
        for symbol in self.config.symbols:
            info = instrument_data.get(symbol, {})
            ytm = info.get("yield", 0)
            maturity_days = info.get("maturity_days", 1)
            credit = info.get("credit_quality", 5.0)

            # Filter by credit quality
            if credit > self.config.credit_quality_min:
                continue

            # Composite score: yield * liquidity penalty * credit bonus
            liquidity_factor = 1.0 / (1.0 + maturity_days / 365.0)
            credit_factor = 1.0 - (credit / 20.0)
            score = ytm * liquidity_factor * credit_factor
            scores[symbol] = score

        if not scores:
            return signals

        # Rank and allocate
        total_investable = 1.0 - self.config.min_cash_reserve
        score_series = pd.Series(scores)
        ranks = score_series.rank(ascending=False)

        # Allocate proportional to rank, capped at max_single_exposure
        rank_weights = 1.0 / ranks
        raw_weights = rank_weights / rank_weights.sum() * total_investable

        for symbol in scores:
            weight = float(min(raw_weights[symbol], self.config.max_single_exposure))
            info = instrument_data.get(symbol, {})

            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=float(min(scores[symbol] / 0.05, 1.0)),
                    target_weight=weight,
                    metadata={
                        "strategy": "liquidity_management",
                        "score": float(scores[symbol]),
                        "yield": float(info.get("yield", 0)),
                        "maturity_days": int(info.get("maturity_days", 0)),
                        "credit_quality": float(info.get("credit_quality", 0)),
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=7,
            extra={"instrument_data": True},
        )

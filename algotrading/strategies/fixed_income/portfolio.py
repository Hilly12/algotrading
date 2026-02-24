"""Fixed Income Portfolio Construction strategies (Sections 5.2-5.4).

Implements:
- BulletPortfolioStrategy (5.2): Concentrate all bonds at a single maturity
  that best matches the rate outlook.
- BarbellPortfolioStrategy (5.3): Combine short and long maturity bonds for
  higher convexity, rebalance to maintain target duration.
- LadderPortfolioStrategy (5.4): Equal allocation across n maturities with
  regular rebalancing to maintain constant portfolio duration.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import computed_field

from algotrading.core.base_config import Config
from algotrading.core.market_data import BondInfo
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class BulletPortfolioStrategyConfig(Config):
    symbols: list[str]
    target_duration: float = 5.0
    rate_lookback: int = 60


class BulletPortfolioStrategy(Strategy[BulletPortfolioStrategyConfig]):
    """Bullet Portfolio (Section 5.2).

    All bonds concentrated at a single maturity point.  The target maturity
    is chosen based on the interest rate outlook:
    - If rates expected to fall: longer maturity (higher duration -> more gain).
    - If rates expected to rise: shorter maturity (lower duration -> less loss).

    Rate outlook is estimated from the slope of recent yield changes.

    Parameters
    ----------
    symbols : list[str]
        Bond symbols/identifiers.
    target_duration : float
        Target portfolio duration in years (default 5.0).
    rate_lookback : int
        Days to look back for rate trend estimation (default 60).
    """

    name: str = "Bullet Portfolio (5.2)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Bond metadata: kwargs["bond_info"] = dict[str, BondInfo] with keys:
        #   "duration", "maturity", "yield", "coupon"
        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        if not bond_info:
            return signals

        # Estimate rate direction from yield data
        rate_direction = 0.0  # positive = rates rising
        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is not None and len(df) >= self.config.rate_lookback:
                # Use close price (or yield if available) to estimate trend
                close = df["Close"]
                if len(close) >= self.config.rate_lookback:
                    recent = close.iloc[-self.config.rate_lookback :]
                    # For bonds: falling price = rising rates
                    ret = (recent.iloc[-1] / recent.iloc[0]) - 1.0
                    rate_direction -= ret  # negative return -> positive rate direction
                    break

        # Select target maturity based on rate outlook
        if rate_direction > 0:
            # Rates rising: prefer shorter duration
            ideal_duration = self.config.target_duration * 0.7
        elif rate_direction < 0:
            # Rates falling: prefer longer duration
            ideal_duration = self.config.target_duration * 1.3
        else:
            ideal_duration = self.config.target_duration

        # Find bonds closest to ideal duration
        candidates: list[tuple[str, float, float]] = []
        for symbol in self.config.symbols:
            info = bond_info.get(symbol, BondInfo())
            if info.duration:
                candidates.append((symbol, info.duration, abs(info.duration - ideal_duration)))

        if not candidates:
            return signals

        # Sort by distance to ideal duration
        candidates.sort(key=lambda x: x[2])

        # Allocate to the closest bonds
        n_bonds = min(3, len(candidates))
        weight = 1.0 / n_bonds

        for symbol, duration, _ in candidates[:n_bonds]:
            strength = float(
                max(0.3, 1.0 - abs(duration - ideal_duration) / ideal_duration)
            )
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=min(strength, 1.0),
                    target_weight=weight,
                    metadata={
                        "strategy": "bullet",
                        "bond_duration": float(duration),
                        "ideal_duration": float(ideal_duration),
                        "rate_direction": float(rate_direction),
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.rate_lookback + 10,
            extra={"bond_info": True},
        )


class BarbellPortfolioStrategyConfig(Config):
    symbols: list[str]
    short_symbols: list[str] = []
    long_symbols: list[str] = []
    target_duration: float = 5.0


class BarbellPortfolioStrategy(Strategy[BarbellPortfolioStrategyConfig]):
    """Barbell Portfolio (Section 5.3).

    Combine short-maturity and long-maturity bonds, skipping intermediate
    maturities.  The barbell has higher convexity than a bullet of the same
    duration, benefiting from large rate moves in either direction.

    The weights of the short and long wings are set to match a target duration:
        w_short * D_short + w_long * D_long = D_target
        w_short + w_long = 1

    Parameters
    ----------
    symbols : list[str]
        Bond symbols.
    short_symbols : list[str]
        Symbols for the short-maturity wing.
    long_symbols : list[str]
        Symbols for the long-maturity wing.
    target_duration : float
        Target portfolio duration (default 5.0).
    """

    name: str = "Barbell Portfolio (5.3)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        if not bond_info:
            return signals

        short_syms = self.config.short_symbols if self.config.short_symbols else []
        long_syms = self.config.long_symbols if self.config.long_symbols else []

        # Auto-detect short/long if not specified
        if not short_syms or not long_syms:
            durations: list[tuple[str, float]] = []
            for sym in self.config.symbols:
                info = bond_info.get(sym, BondInfo())
                if info.duration:
                    durations.append((sym, info.duration))
            durations.sort(key=lambda x: x[1])
            if len(durations) < 2:
                return signals
            mid = len(durations) // 2
            short_syms = [s for s, _ in durations[:mid]]
            long_syms = [s for s, _ in durations[mid:]]

        # Compute average durations for each wing
        short_durations = [
            (bond_info.get(s, BondInfo()).duration or 1.0) for s in short_syms
        ]
        long_durations = [(bond_info.get(s, BondInfo()).duration or 10.0) for s in long_syms]

        d_short = np.mean(short_durations) if short_durations else 1.0
        d_long = np.mean(long_durations) if long_durations else 10.0

        if abs(d_long - d_short) < 0.01:
            return signals

        # Solve for weights: w_long * D_long + (1-w_long) * D_short = D_target
        w_long = (self.config.target_duration - d_short) / (d_long - d_short)
        w_long = float(np.clip(w_long, 0.0, 1.0))
        w_short = 1.0 - w_long

        # Distribute within each wing
        short_weight = w_short / max(len(short_syms), 1)
        long_weight = w_long / max(len(long_syms), 1)

        for sym in short_syms:
            dur = bond_info.get(sym, BondInfo()).duration or d_short
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=sym,
                    signal_type=SignalType.LONG,
                    strength=0.7,
                    target_weight=short_weight,
                    metadata={
                        "strategy": "barbell",
                        "wing": "short",
                        "duration": float(dur),
                        "wing_weight": float(w_short),
                    },
                )
            )

        for sym in long_syms:
            dur = bond_info.get(sym, BondInfo()).duration or d_long
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=sym,
                    signal_type=SignalType.LONG,
                    strength=0.7,
                    target_weight=long_weight,
                    metadata={
                        "strategy": "barbell",
                        "wing": "long",
                        "duration": float(dur),
                        "wing_weight": float(w_long),
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"bond_info": True},
        )


class LadderPortfolioStrategyConfig(Config):
    symbols: list[str]

    @computed_field
    @property
    def n_rungs(self) -> int:
        return len(self.symbols)


class LadderPortfolioStrategy(Strategy[LadderPortfolioStrategyConfig]):
    """Ladder Portfolio (Section 5.4).

    Equal allocation across bonds of different maturities (e.g., 1, 2, 3, ...,
    10 years).  As bonds mature, proceeds are reinvested at the longest rung
    of the ladder, maintaining a roughly constant average duration over time.

    Parameters
    ----------
    symbols : list[str]
        Bond symbols sorted by maturity (shortest first).
    n_rungs : int
        Number of maturity rungs (default: len(symbols)).
    """

    name: str = "Ladder Portfolio (5.4)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")

        # Sort symbols by maturity if bond_info available
        if bond_info:
            sorted_syms = sorted(
                [s for s in self.config.symbols if s in bond_info],
                key=lambda s: bond_info[s].maturity,
            )
        else:
            sorted_syms = list(self.config.symbols)

        if not sorted_syms:
            return signals

        n_rungs = min(self.config.n_rungs, len(sorted_syms))
        # Select evenly spaced rungs
        if len(sorted_syms) > n_rungs:
            indices = np.linspace(0, len(sorted_syms) - 1, n_rungs, dtype=int)
            selected = [sorted_syms[i] for i in indices]
        else:
            selected = sorted_syms

        weight = 1.0 / len(selected)

        for symbol in selected:
            duration = None
            maturity = None
            if bond_info and symbol in bond_info:
                duration = bond_info[symbol].duration if bond_info[symbol].duration else None
                maturity = bond_info[symbol].maturity if bond_info[symbol].maturity else None

            signals.append(
                Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=0.6,
                    target_weight=weight,
                    metadata={
                        "strategy": "ladder",
                        "duration": float(duration) if duration else None,
                        "maturity": float(maturity) if maturity else None,
                        "n_rungs": n_rungs,
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"bond_info": True},
        )

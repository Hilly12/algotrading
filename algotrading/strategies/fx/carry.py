"""FX Carry Trade strategies (Sections 8.2, 8.2.1, 8.3).

Implements:
- FXCarryStrategy (8.2): Long high-yield currencies, short low-yield currencies
  weighted by interest rate differential.
- HighMinusLowCarryStrategy (8.2.1): Sort currencies by interest rate differential,
  long top quintile, short bottom quintile.
- DollarCarryStrategy (8.3): If average foreign rate > US rate, go long a basket
  of foreign currencies (funded by USD); otherwise go short.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class FXCarryStrategy(Strategy):
    """FX Carry Trade (Section 8.2).

    Go long currencies with high short-term interest rates and short those with
    low rates.  The carry return comes from the interest rate differential;
    price appreciation / depreciation is the additional P&L.

    Interest rate data is passed via kwargs:
        kwargs["interest_rates"]: dict[str, float] mapping currency symbol to
        its annualized short-term interest rate (e.g., overnight or 3-month).

    The strategy longs currencies whose rate exceeds the median by at least
    *min_differential* and shorts those below the median by the same margin.

    Parameters
    ----------
    symbols : list[str]
        FX pair symbols (e.g., ["EURUSD", "GBPUSD", "AUDUSD"]).
    min_differential : float
        Minimum rate differential vs. median to trigger a signal (default 0.005).
    """

    name: str = "FX Carry Trade (8.2)"
    asset_classes: list[AssetClass] = [AssetClass.FOREX]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "min_differential": 0.005,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        interest_rates: dict[str, float] | None = kwargs.get("interest_rates")
        if not interest_rates:
            return signals

        # Filter to symbols we have rate data for
        available = {s: interest_rates[s] for s in self.symbols if s in interest_rates}
        if len(available) < 2:
            return signals

        rates = pd.Series(available)
        median_rate = rates.median()

        n_long = int((rates > median_rate + self.min_differential).sum())
        n_short = int((rates < median_rate - self.min_differential).sum())

        for symbol, rate in rates.items():
            diff = rate - median_rate
            if diff > self.min_differential:
                strength = float(min(abs(diff) / 0.05, 1.0))
                weight = 1.0 / max(n_long, 1)
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    target_weight=weight,
                    metadata={"interest_rate": float(rate),
                              "rate_differential": float(diff)},
                ))
            elif diff < -self.min_differential:
                strength = float(min(abs(diff) / 0.05, 1.0))
                weight = -1.0 / max(n_short, 1)
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    target_weight=weight,
                    metadata={"interest_rate": float(rate),
                              "rate_differential": float(diff)},
                ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"interest_rates": True},
        )


class HighMinusLowCarryStrategy(Strategy):
    """High-Minus-Low FX Carry (Section 8.2.1).

    Sort currencies by interest rate differential, long the top quintile,
    short the bottom quintile.  This is the standard Lustig-Roussanov-Verdelhan
    (2011) HML_FX factor construction.

    Parameters
    ----------
    symbols : list[str]
        FX pair symbols.
    long_pct : float
        Percentile threshold for long positions (default 0.8, i.e. top quintile).
    short_pct : float
        Percentile threshold for short positions (default 0.2).
    base_rate : float
        Domestic (USD) interest rate for differential calculation (default 0.05).
    """

    name: str = "HML FX Carry (8.2.1)"
    asset_classes: list[AssetClass] = [AssetClass.FOREX]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "long_pct": 0.8,
            "short_pct": 0.2,
            "base_rate": 0.05,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        interest_rates: dict[str, float] | None = kwargs.get("interest_rates")
        if not interest_rates:
            return signals

        # Compute interest rate differential: foreign rate - domestic rate
        differentials: dict[str, float] = {}
        for symbol in self.symbols:
            if symbol in interest_rates:
                differentials[symbol] = interest_rates[symbol] - self.base_rate

        if len(differentials) < 3:
            return signals

        diffs = pd.Series(differentials)
        ranks = diffs.rank(pct=True)

        n_long = int((ranks >= self.long_pct).sum())
        n_short = int((ranks <= self.short_pct).sum())

        for symbol, pct_rank in ranks.items():
            if pct_rank >= self.long_pct:
                strength = float((pct_rank - self.long_pct) / (1.0 - self.long_pct))
                weight = 1.0 / max(n_long, 1)
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=min(strength, 1.0),
                    target_weight=weight,
                    metadata={"rate_differential": float(diffs[symbol]),
                              "percentile_rank": float(pct_rank)},
                ))
            elif pct_rank <= self.short_pct:
                strength = float((self.short_pct - pct_rank) / self.short_pct)
                weight = -1.0 / max(n_short, 1)
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.SHORT,
                    strength=min(strength, 1.0),
                    target_weight=weight,
                    metadata={"rate_differential": float(diffs[symbol]),
                              "percentile_rank": float(pct_rank)},
                ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"interest_rates": True},
        )


class DollarCarryStrategy(Strategy):
    """Dollar Carry Trade (Section 8.3).

    If the average foreign short-term interest rate exceeds the US rate, go
    long a basket of foreign currencies (funded by borrowing in USD).  If the
    US rate is higher, go short the basket (borrow foreign, invest in USD).

    Parameters
    ----------
    symbols : list[str]
        FX pair symbols representing foreign currencies vs. USD.
    us_rate_key : str
        Key in interest_rates dict for the US rate (default "USD").
    threshold : float
        Minimum spread to trigger the trade (default 0.001).
    """

    name: str = "Dollar Carry Trade (8.3)"
    asset_classes: list[AssetClass] = [AssetClass.FOREX]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "us_rate_key": "USD",
            "threshold": 0.001,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        interest_rates: dict[str, float] | None = kwargs.get("interest_rates")
        if not interest_rates or self.us_rate_key not in interest_rates:
            return signals

        us_rate = interest_rates[self.us_rate_key]

        # Collect foreign rates for each symbol
        foreign_rates: dict[str, float] = {}
        for symbol in self.symbols:
            if symbol in interest_rates:
                foreign_rates[symbol] = interest_rates[symbol]

        if not foreign_rates:
            return signals

        avg_foreign_rate = np.mean(list(foreign_rates.values()))
        spread = avg_foreign_rate - us_rate
        strength = float(min(abs(spread) / 0.03, 1.0))

        if spread > self.threshold:
            # Average foreign rate > US rate: long foreign basket, short USD
            weight = 1.0 / len(foreign_rates)
            for symbol in foreign_rates:
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    target_weight=weight,
                    metadata={"avg_foreign_rate": float(avg_foreign_rate),
                              "us_rate": float(us_rate),
                              "spread": float(spread)},
                ))
        elif spread < -self.threshold:
            # US rate > average foreign rate: short foreign basket, long USD
            weight = -1.0 / len(foreign_rates)
            for symbol in foreign_rates:
                signals.append(Signal(
                    timestamp=now,
                    symbol=symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    target_weight=weight,
                    metadata={"avg_foreign_rate": float(avg_foreign_rate),
                              "us_rate": float(us_rate),
                              "spread": float(spread)},
                ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"interest_rates": True},
        )

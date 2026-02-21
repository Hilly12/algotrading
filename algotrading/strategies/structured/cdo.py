"""CDO (Collateralized Debt Obligation) Carry strategies (Sections 11.2-11.6).

Implements tranche-level strategies for synthetic CDOs:
- EquityTrancheIndexHedge (11.2): Long equity tranche, short CDS index.
- SeniorMezzanineIndexHedge (11.3): Long senior/mezzanine, short index.
- TrancheHedgeStrategy (11.4): Long one tranche, short another.
- CDSHedgeStrategy (11.5): Hedge tranche exposure with single-name CDS.
- CurveTradeStrategy (11.6): Trade the term structure of tranche spreads.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class EquityTrancheIndexHedge(Strategy):
    """Equity Tranche-Index Hedging (Section 11.2).

    Long the equity tranche of a synthetic CDO (e.g., 0-3% of CDX/iTraxx),
    hedged by shorting the CDS index.  The equity tranche earns high carry
    (wide spread) while the index short offsets systematic spread widening.

    The hedge ratio is determined by tranche delta (sensitivity to index moves):
        Hedge_notional = Tranche_notional * Tranche_delta

    Data expectations:
        kwargs["tranche_data"]: dict with "equity_spread", "equity_delta",
            "index_spread", "tranche_notional".

    Parameters
    ----------
    symbols : list[str]
        [equity_tranche_symbol, index_symbol].
    min_carry : float
        Minimum carry (tranche spread - hedge cost) in bps (default 100).
    """

    name: str = "Equity Tranche-Index Hedge (11.2)"
    asset_classes: list[AssetClass] = [AssetClass.STRUCTURED, AssetClass.SWAP]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "equity_symbol": symbols[0] if len(symbols) >= 2 else "CDX_0_3",
            "index_symbol": symbols[1] if len(symbols) >= 2 else "CDX_IG",
            "min_carry": 100.0,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        tranche_data: dict[str, Any] | None = kwargs.get("tranche_data")
        if not tranche_data:
            return signals

        equity_spread = tranche_data.get("equity_spread", 0)
        equity_delta = tranche_data.get("equity_delta", 5.0)
        index_spread = tranche_data.get("index_spread", 0)

        # Carry = spread earned on equity tranche - cost of index hedge
        carry = equity_spread - abs(equity_delta) * index_spread

        if carry < self.min_carry:
            return signals

        strength = float(min(carry / 500.0, 1.0))

        legs = [
            SignalLeg(symbol=self.equity_symbol, signal_type=SignalType.LONG,
                      ratio=1.0, metadata={"role": "equity_tranche"}),
            SignalLeg(symbol=self.index_symbol, signal_type=SignalType.SHORT,
                      ratio=abs(equity_delta),
                      metadata={"role": "index_hedge", "delta": equity_delta}),
        ]

        signals.append(Signal(
            timestamp=now,
            symbol=self.equity_symbol,
            signal_type=SignalType.LONG,
            strength=strength,
            legs=legs,
            metadata={
                "strategy": "equity_tranche_index_hedge",
                "equity_spread": float(equity_spread),
                "index_spread": float(index_spread),
                "carry": float(carry),
                "hedge_delta": float(equity_delta),
            },
        ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.equity_symbol, self.index_symbol],
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"tranche_data": True},
        )


class SeniorMezzanineIndexHedge(Strategy):
    """Senior/Mezzanine Tranche-Index Hedging (Section 11.3).

    Similar to equity tranche hedging but for senior (e.g., 7-10%) or
    mezzanine (e.g., 3-7%) tranches.  These tranches have lower delta
    to the index, resulting in smaller hedge ratios but also lower carry.

    Parameters
    ----------
    symbols : list[str]
        [tranche_symbol, index_symbol].
    tranche_type : str
        "senior" or "mezzanine" (default "mezzanine").
    min_carry : float
        Minimum carry to enter (default 30 bps).
    """

    name: str = "Senior/Mezzanine Tranche-Index Hedge (11.3)"
    asset_classes: list[AssetClass] = [AssetClass.STRUCTURED, AssetClass.SWAP]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "tranche_symbol": symbols[0] if symbols else "CDX_3_7",
            "index_symbol": symbols[1] if len(symbols) >= 2 else "CDX_IG",
            "tranche_type": "mezzanine",
            "min_carry": 30.0,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        tranche_data: dict[str, Any] | None = kwargs.get("tranche_data")
        if not tranche_data:
            return signals

        tranche_spread = tranche_data.get("tranche_spread", 0)
        tranche_delta = tranche_data.get("tranche_delta", 1.0)
        index_spread = tranche_data.get("index_spread", 0)

        carry = tranche_spread - abs(tranche_delta) * index_spread

        if carry < self.min_carry:
            return signals

        strength = float(min(carry / 200.0, 1.0))

        legs = [
            SignalLeg(symbol=self.tranche_symbol, signal_type=SignalType.LONG,
                      ratio=1.0, metadata={"role": f"{self.tranche_type}_tranche"}),
            SignalLeg(symbol=self.index_symbol, signal_type=SignalType.SHORT,
                      ratio=abs(tranche_delta),
                      metadata={"role": "index_hedge"}),
        ]

        signals.append(Signal(
            timestamp=now,
            symbol=self.tranche_symbol,
            signal_type=SignalType.LONG,
            strength=strength,
            legs=legs,
            metadata={
                "strategy": f"{self.tranche_type}_tranche_index_hedge",
                "tranche_spread": float(tranche_spread),
                "carry": float(carry),
                "hedge_delta": float(tranche_delta),
            },
        ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.tranche_symbol, self.index_symbol],
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"tranche_data": True},
        )


class TrancheHedgeStrategy(Strategy):
    """Tranche Hedging (Section 11.4).

    Long one tranche and short another to capture relative value between
    tranches.  For example, long equity (0-3%) and short mezzanine (3-7%)
    when equity is cheap relative to mezzanine, after accounting for the
    correlation sensitivity.

    Parameters
    ----------
    symbols : list[str]
        [long_tranche, short_tranche].
    min_spread_diff : float
        Minimum spread difference to enter (default 50 bps).
    """

    name: str = "Tranche Hedge (11.4)"
    asset_classes: list[AssetClass] = [AssetClass.STRUCTURED]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "long_tranche": symbols[0] if len(symbols) >= 2 else "",
            "short_tranche": symbols[1] if len(symbols) >= 2 else "",
            "min_spread_diff": 50.0,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        tranche_data: dict[str, Any] | None = kwargs.get("tranche_data")
        if not tranche_data:
            return signals

        long_spread = tranche_data.get("long_tranche_spread", 0)
        short_spread = tranche_data.get("short_tranche_spread", 0)
        long_delta = tranche_data.get("long_tranche_delta", 1.0)
        short_delta = tranche_data.get("short_tranche_delta", 1.0)

        spread_diff = long_spread - short_spread
        if spread_diff < self.min_spread_diff:
            return signals

        # Hedge ratio based on deltas
        hedge_ratio = long_delta / short_delta if short_delta != 0 else 1.0
        strength = float(min(spread_diff / 300.0, 1.0))

        legs = [
            SignalLeg(symbol=self.long_tranche, signal_type=SignalType.LONG,
                      ratio=1.0, metadata={"role": "long_tranche"}),
            SignalLeg(symbol=self.short_tranche, signal_type=SignalType.SHORT,
                      ratio=abs(hedge_ratio), metadata={"role": "short_tranche"}),
        ]

        signals.append(Signal(
            timestamp=now,
            symbol=self.long_tranche,
            signal_type=SignalType.LONG,
            strength=strength,
            legs=legs,
            metadata={
                "strategy": "tranche_hedge",
                "spread_diff": float(spread_diff),
                "hedge_ratio": float(hedge_ratio),
            },
        ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"tranche_data": True},
        )


class CDSHedgeStrategy(Strategy):
    """CDS Hedging (Section 11.5).

    Hedge tranche exposure with single-name CDS rather than the index.
    This allows targeted hedging of the names with the highest contribution
    to tranche risk (e.g., highest spread or highest notional in the portfolio).

    Parameters
    ----------
    symbols : list[str]
        Tranche + single-name CDS symbols.
    tranche_symbol : str
        Symbol for the CDO tranche.
    top_n_names : int
        Number of single-name CDS to use for hedging (default 5).
    """

    name: str = "CDS Hedge (11.5)"
    asset_classes: list[AssetClass] = [AssetClass.STRUCTURED, AssetClass.SWAP]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "tranche_symbol": symbols[0] if symbols else "",
            "top_n_names": 5,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        tranche_data: dict[str, Any] | None = kwargs.get("tranche_data")
        cds_spreads: dict[str, float] | None = kwargs.get("cds_spreads")

        if not tranche_data or not cds_spreads:
            return signals

        tranche_notional = tranche_data.get("tranche_notional", 10_000_000)
        name_deltas: dict[str, float] = tranche_data.get("name_deltas", {})

        # Select top N names by delta (risk contribution)
        sorted_names = sorted(name_deltas.items(), key=lambda x: abs(x[1]), reverse=True)
        top_names = sorted_names[:self.top_n_names]

        if not top_names:
            return signals

        legs = [
            SignalLeg(symbol=self.tranche_symbol, signal_type=SignalType.LONG,
                      ratio=1.0, metadata={"role": "tranche"}),
        ]

        for name, delta in top_names:
            if name in cds_spreads:
                legs.append(SignalLeg(
                    symbol=name,
                    signal_type=SignalType.SHORT,
                    ratio=abs(delta),
                    metadata={"role": "cds_hedge", "name_delta": float(delta)},
                ))

        signals.append(Signal(
            timestamp=now,
            symbol=self.tranche_symbol,
            signal_type=SignalType.LONG,
            strength=0.6,
            legs=legs,
            metadata={
                "strategy": "cds_hedge",
                "n_hedges": len(top_names),
                "tranche_notional": float(tranche_notional),
            },
        ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"tranche_data": True, "cds_spreads": True},
        )


class CurveTradeStrategy(Strategy):
    """CDO Curve Trades (Section 11.6).

    Trade the term structure of CDO tranche spreads.  For example, if the
    5Y-10Y spread on the equity tranche is historically wide, sell the 10Y
    tranche and buy the 5Y tranche (flattener).

    Parameters
    ----------
    symbols : list[str]
        Tranche symbols at different maturities.
    short_tenor_symbol : str
        Symbol for the short-tenor tranche.
    long_tenor_symbol : str
        Symbol for the long-tenor tranche.
    lookback : int
        Z-score lookback window (default 252).
    entry_z : float
        Z-score entry threshold (default 1.5).
    """

    name: str = "CDO Curve Trade (11.6)"
    asset_classes: list[AssetClass] = [AssetClass.STRUCTURED]

    def __init__(self, symbols: list[str], **params: Any) -> None:
        self.symbols = symbols
        defaults: dict[str, Any] = {
            "short_tenor_symbol": symbols[0] if len(symbols) >= 2 else "",
            "long_tenor_symbol": symbols[1] if len(symbols) >= 2 else "",
            "lookback": 252,
            "entry_z": 1.5,
        }
        defaults.update(params)
        super().__init__(**defaults)

    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        short_df = data.get(self.short_tenor_symbol)
        long_df = data.get(self.long_tenor_symbol)

        if short_df is None or long_df is None:
            return signals
        if len(short_df) < self.lookback or len(long_df) < self.lookback:
            return signals

        short_close = short_df["Close"]
        long_close = long_df["Close"]

        common = short_close.index.intersection(long_close.index)
        if len(common) < self.lookback:
            return signals

        spread = long_close.loc[common] - short_close.loc[common]

        mean_val = spread.rolling(self.lookback).mean().iloc[-1]
        std_val = spread.rolling(self.lookback).std().iloc[-1]

        if std_val <= 0 or np.isnan(std_val):
            return signals

        z_score = (spread.iloc[-1] - mean_val) / std_val

        if z_score > self.entry_z:
            # Spread is wide: flattener
            strength = float(min((z_score - self.entry_z) / 2.0, 1.0))
            legs = [
                SignalLeg(symbol=self.short_tenor_symbol, signal_type=SignalType.LONG,
                          ratio=1.0, metadata={"role": "short_tenor"}),
                SignalLeg(symbol=self.long_tenor_symbol, signal_type=SignalType.SHORT,
                          ratio=1.0, metadata={"role": "long_tenor"}),
            ]
            signals.append(Signal(
                timestamp=now,
                symbol=self.long_tenor_symbol,
                signal_type=SignalType.SHORT,
                strength=strength,
                legs=legs,
                metadata={"strategy": "cdo_curve_flattener", "z_score": float(z_score)},
            ))
        elif z_score < -self.entry_z:
            # Spread is narrow: steepener
            strength = float(min((abs(z_score) - self.entry_z) / 2.0, 1.0))
            legs = [
                SignalLeg(symbol=self.short_tenor_symbol, signal_type=SignalType.SHORT,
                          ratio=1.0, metadata={"role": "short_tenor"}),
                SignalLeg(symbol=self.long_tenor_symbol, signal_type=SignalType.LONG,
                          ratio=1.0, metadata={"role": "long_tenor"}),
            ]
            signals.append(Signal(
                timestamp=now,
                symbol=self.long_tenor_symbol,
                signal_type=SignalType.LONG,
                strength=strength,
                legs=legs,
                metadata={"strategy": "cdo_curve_steepener", "z_score": float(z_score)},
            ))

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.short_tenor_symbol, self.long_tenor_symbol],
            timeframe=Timeframe.DAILY,
            lookback_days=self.lookback + 10,
        )

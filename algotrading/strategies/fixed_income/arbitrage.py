"""Fixed Income Arbitrage strategies (Sections 5.14-5.15).

Implements:
- CDSBasisArbStrategy (5.14): Buy the bond + buy CDS protection when the
  CDS basis (CDS spread - bond spread) is negative, implying the bond is cheap
  relative to the CDS market.
- SwapSpreadArbStrategy (5.15): Trade the difference between the interest rate
  swap rate and the Treasury bond yield (the swap spread) based on expectations
  of LIBOR/SOFR direction and credit conditions.
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.market_data import BondInfo
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class CDSBasisArbStrategyConfig(Config):
    symbols: list[str]
    entry_basis_threshold: float = 0.0020
    exit_basis_threshold: float = 0.0005


class CDSBasisArbStrategy(Strategy[CDSBasisArbStrategyConfig]):
    """CDS Basis Arbitrage (Section 5.14).

    The CDS basis is defined as:
        Basis = CDS_spread - Bond_spread (Z-spread or ASW spread)

    When the basis is negative (bond spread > CDS spread), the bond is
    relatively cheap: buy the bond and buy CDS protection.  The trade earns
    the basis as carry and profits if the basis converges to zero.

    When the basis is positive, the bond is relatively expensive: short the
    bond (if possible) and sell CDS protection.

    Data expectations:
        kwargs["cds_spreads"]: dict[str, float] mapping symbol to CDS spread.
        kwargs["bond_info"]: includes "spread" or "z_spread".

    Parameters
    ----------
    symbols : list[str]
        Bond symbols that have corresponding CDS.
    entry_basis_threshold : float
        Minimum absolute basis to enter (default 20 bps = 0.0020).
    exit_basis_threshold : float
        Basis level to exit (default 5 bps = 0.0005).
    """

    name: str = "CDS Basis Arbitrage (5.14)"
    asset_classes: list[AssetClass] = [AssetClass.BOND, AssetClass.SWAP]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        cds_spreads: dict[str, float] | None = kwargs.get("cds_spreads")
        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")

        if not cds_spreads or not bond_info:
            return signals

        for symbol in self.config.symbols:
            cds = cds_spreads.get(symbol)
            info = bond_info.get(symbol, BondInfo())
            bond_spread = info.spread or info.z_spread

            if cds is None or bond_spread is None:
                continue

            basis = cds - bond_spread

            if basis < -self.config.entry_basis_threshold:
                # Negative basis: bond is cheap. Buy bond + buy CDS protection.
                strength = float(min(abs(basis) / 0.0100, 1.0))
                cds_symbol = f"{symbol}_CDS"

                legs = [
                    SignalLeg(
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        ratio=1.0,
                        metadata={"role": "long_bond"},
                    ),
                    SignalLeg(
                        symbol=cds_symbol,
                        signal_type=SignalType.LONG,
                        ratio=1.0,
                        metadata={"role": "buy_protection"},
                    ),
                ]

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        legs=legs,
                        metadata={
                            "strategy": "negative_basis_trade",
                            "cds_spread": float(cds),
                            "bond_spread": float(bond_spread),
                            "basis": float(basis),
                        },
                    )
                )
            elif basis > self.config.entry_basis_threshold:
                # Positive basis: bond is expensive. Short bond + sell CDS.
                strength = float(min(abs(basis) / 0.0100, 1.0))
                cds_symbol = f"{symbol}_CDS"

                legs = [
                    SignalLeg(
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        ratio=1.0,
                        metadata={"role": "short_bond"},
                    ),
                    SignalLeg(
                        symbol=cds_symbol,
                        signal_type=SignalType.SHORT,
                        ratio=1.0,
                        metadata={"role": "sell_protection"},
                    ),
                ]

                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        legs=legs,
                        metadata={
                            "strategy": "positive_basis_trade",
                            "cds_spread": float(cds),
                            "bond_spread": float(bond_spread),
                            "basis": float(basis),
                        },
                    )
                )
            elif abs(basis) < self.config.exit_basis_threshold:
                # Basis converged: exit
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.EXIT,
                        strength=0.5,
                        metadata={"reason": "basis_converged", "basis": float(basis)},
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"cds_spreads": True, "bond_info": True},
        )


class SwapSpreadArbStrategyConfig(Config):
    symbols: list[str]
    swap_symbol: str
    treasury_symbol: str
    lookback: int = 252
    entry_z: float = 1.5
    exit_z: float = 0.5


class SwapSpreadArbStrategy(Strategy[SwapSpreadArbStrategyConfig]):
    """Swap Spread Arbitrage (Section 5.15).

    The swap spread = IRS fixed rate - Treasury yield (at same maturity).
    Historically, the swap spread reflects bank credit risk (LIBOR/SOFR vs.
    Treasuries).

    Trade the swap spread based on:
    - Widening expectation: pay fixed on the swap + buy Treasury (receive fixed).
    - Tightening expectation: receive fixed on the swap + short Treasury.

    Use z-score of the swap spread to identify entry/exit levels.

    Data expectations:
        data[treasury_symbol]: Treasury bond price data.
        data[swap_symbol]: Swap rate data (or kwargs["swap_rates"]).
        kwargs["swap_rates"]: dict[str, float] mapping maturity to swap rate.

    Parameters
    ----------
    symbols : list[str]
        Treasury symbols.
    swap_symbol : str
        Symbol or key for swap rate data.
    treasury_symbol : str
        Symbol for the Treasury bond.
    lookback : int
        Z-score lookback (default 252).
    entry_z : float
        Entry threshold (default 1.5).
    exit_z : float
        Exit threshold (default 0.5).
    """

    name: str = "Swap Spread Arbitrage (5.15)"
    asset_classes: list[AssetClass] = [AssetClass.BOND, AssetClass.SWAP]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        swap_df = data.get(self.config.swap_symbol)
        tsy_df = data.get(self.config.treasury_symbol)

        if swap_df is None or tsy_df is None:
            return signals
        if len(swap_df) < self.config.lookback or len(tsy_df) < self.config.lookback:
            return signals

        # Swap spread = swap rate - treasury yield
        # Using Close as proxy
        swap_close = swap_df["Close"]
        tsy_close = tsy_df["Close"]

        common = swap_close.index.intersection(tsy_close.index)
        if len(common) < self.config.lookback:
            return signals

        spread = swap_close.loc[common] - tsy_close.loc[common]

        rolling_mean = spread.rolling(self.config.lookback).mean()
        rolling_std = spread.rolling(self.config.lookback).std()

        current = spread.iloc[-1]
        mean_val = rolling_mean.iloc[-1]
        std_val = rolling_std.iloc[-1]

        if std_val <= 0 or np.isnan(std_val):
            return signals

        z_score = (current - mean_val) / std_val

        if z_score > self.config.entry_z:
            # Spread is wide: expect tightening.
            # Receive fixed on swap + short Treasury (or buy Treasury in price terms).
            strength = float(min((z_score - self.config.entry_z) / 2.0, 1.0))
            legs = [
                SignalLeg(
                    symbol=self.config.swap_symbol,
                    signal_type=SignalType.LONG,
                    ratio=1.0,
                    metadata={"role": "receive_fixed_swap"},
                ),
                SignalLeg(
                    symbol=self.config.treasury_symbol,
                    signal_type=SignalType.SHORT,
                    ratio=1.0,
                    metadata={"role": "short_treasury"},
                ),
            ]
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.swap_symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    legs=legs,
                    metadata={
                        "strategy": "swap_spread_tightener",
                        "swap_spread": float(current),
                        "z_score": float(z_score),
                    },
                )
            )
        elif z_score < -self.config.entry_z:
            # Spread is narrow: expect widening.
            # Pay fixed on swap + long Treasury.
            strength = float(min((abs(z_score) - self.config.entry_z) / 2.0, 1.0))
            legs = [
                SignalLeg(
                    symbol=self.config.swap_symbol,
                    signal_type=SignalType.SHORT,
                    ratio=1.0,
                    metadata={"role": "pay_fixed_swap"},
                ),
                SignalLeg(
                    symbol=self.config.treasury_symbol,
                    signal_type=SignalType.LONG,
                    ratio=1.0,
                    metadata={"role": "long_treasury"},
                ),
            ]
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.swap_symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    legs=legs,
                    metadata={
                        "strategy": "swap_spread_widener",
                        "swap_spread": float(current),
                        "z_score": float(z_score),
                    },
                )
            )
        elif abs(z_score) < self.config.exit_z:
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.swap_symbol,
                    signal_type=SignalType.EXIT,
                    strength=0.5,
                    metadata={"reason": "spread_normalized", "z_score": float(z_score)},
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.treasury_symbol, self.config.swap_symbol],
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.lookback + 10,
            extra={"swap_rates": True},
        )

"""Tax Arbitrage strategies (Sections 13.1-13.2.1).

Implements:
- MunicipalBondTaxArbStrategy (13.1): Exploit after-tax yield differentials
  between tax-exempt municipal bonds and taxable Treasury/corporate bonds.
- CrossBorderTaxArbStrategy (13.2, 13.2.1): Exploit different tax treatments
  of income across jurisdictions (e.g., dividend withholding tax differentials).
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import computed_field

from algotrading.core.base_config import Config
from algotrading.core.market_data import BondInfo, DividendData
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class MunicipalBondTaxArbStrategyConfig(Config):
    muni_symbol: str = "MUB"
    treasury_symbol: str = "TLT"
    marginal_tax_rate: float = 0.37
    lookback: int = 252
    entry_z: float = 1.5
    exit_z: float = 0.5

    @computed_field
    @property
    def symbols(self) -> list[str]:
        return [self.muni_symbol, self.treasury_symbol]


class MunicipalBondTaxArbStrategy(Strategy[MunicipalBondTaxArbStrategyConfig]):
    """Municipal Bond Tax Arbitrage (Section 13.1).

    Compare the after-tax yield of taxable bonds to the tax-exempt yield
    of municipal bonds.  The "muni ratio" = muni yield / Treasury yield
    measures relative value.

    When the muni ratio is high (munis cheap relative to Treasuries on an
    after-tax basis): long munis, short Treasuries.
    When low (munis rich): short munis, long Treasuries.

    After-tax Treasury yield = Treasury yield * (1 - marginal_tax_rate)
    If muni yield > after-tax Treasury yield: munis are attractive.

    Parameters
    ----------
    symbols : list[str]
        [muni_symbol, treasury_symbol].
    muni_symbol : str
        Municipal bond index/ETF symbol.
    treasury_symbol : str
        Treasury bond symbol.
    marginal_tax_rate : float
        Investor's marginal tax rate (default 0.37 = 37%).
    lookback : int
        Z-score lookback for the muni ratio (default 252).
    entry_z : float
        Z-score threshold (default 1.5).
    """

    name: str = "Municipal Bond Tax Arb (13.1)"
    asset_classes: list[AssetClass] = [AssetClass.BOND]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        muni_df = data.get(self.config.muni_symbol)
        tsy_df = data.get(self.config.treasury_symbol)

        if muni_df is None or tsy_df is None:
            return signals

        common = muni_df.index.intersection(tsy_df.index)
        if len(common) < self.config.lookback:
            return signals

        muni_close = muni_df["Close"].loc[common]
        tsy_close = tsy_df["Close"].loc[common]

        # Muni ratio (price-based proxy: muni outperformance)
        ratio = muni_close / tsy_close

        rolling_mean = ratio.rolling(self.config.lookback).mean()
        rolling_std = ratio.rolling(self.config.lookback).std()

        current = ratio.iloc[-1]
        mean_val = rolling_mean.iloc[-1]
        std_val = rolling_std.iloc[-1]

        if std_val <= 0 or np.isnan(std_val):
            return signals

        z_score = (current - mean_val) / std_val

        # Also check with yield data if available
        bond_info: dict[str, BondInfo] | None = kwargs.get("bond_info")
        muni_yield = None
        tsy_yield = None
        if bond_info:
            muni_info = bond_info.get(self.config.muni_symbol, BondInfo())
            tsy_bond_info = bond_info.get(self.config.treasury_symbol, BondInfo())
            muni_yield = muni_info.yield_ or None
            tsy_yield = tsy_bond_info.yield_ or None

        tax_equiv_yield = None
        if muni_yield is not None and self.config.marginal_tax_rate < 1.0:
            tax_equiv_yield = muni_yield / (1.0 - self.config.marginal_tax_rate)

        if z_score < -self.config.entry_z:
            # Munis cheap (low ratio): long munis, short Treasuries
            strength = float(min((abs(z_score) - self.config.entry_z) / 2.0, 1.0))

            # If we have yield data, enhance the signal
            if tax_equiv_yield is not None and tsy_yield is not None:
                if tax_equiv_yield > tsy_yield:
                    strength = min(strength + 0.2, 1.0)

            legs = [
                SignalLeg(
                    symbol=self.config.muni_symbol,
                    signal_type=SignalType.LONG,
                    ratio=1.0,
                    metadata={"role": "long_muni"},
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
                    symbol=self.config.muni_symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    legs=legs,
                    metadata={
                        "strategy": "muni_tax_arb_long",
                        "muni_ratio_z": float(z_score),
                        "tax_equiv_yield": float(tax_equiv_yield)
                        if tax_equiv_yield
                        else None,
                        "treasury_yield": float(tsy_yield) if tsy_yield else None,
                        "tax_rate": self.config.marginal_tax_rate,
                    },
                )
            )
        elif z_score > self.config.entry_z:
            # Munis rich: short munis, long Treasuries
            strength = float(min((z_score - self.config.entry_z) / 2.0, 1.0))
            legs = [
                SignalLeg(
                    symbol=self.config.muni_symbol,
                    signal_type=SignalType.SHORT,
                    ratio=1.0,
                    metadata={"role": "short_muni"},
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
                    symbol=self.config.muni_symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    legs=legs,
                    metadata={
                        "strategy": "muni_tax_arb_short",
                        "muni_ratio_z": float(z_score),
                        "tax_rate": self.config.marginal_tax_rate,
                    },
                )
            )
        elif abs(z_score) < self.config.exit_z:
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.muni_symbol,
                    signal_type=SignalType.EXIT,
                    strength=0.5,
                    metadata={"reason": "ratio_normalized", "z_score": float(z_score)},
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.muni_symbol, self.config.treasury_symbol],
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.lookback + 10,
            extra={"bond_info": True},
        )


class CrossBorderTaxArbStrategyConfig(Config):
    symbols: list[str]
    home_tax_rate: float = 0.15
    foreign_tax_rate: float = 0.30
    min_div_yield: float = 0.02
    ex_date_lookback: int = 5


class CrossBorderTaxArbStrategy(Strategy[CrossBorderTaxArbStrategyConfig]):
    """Cross-Border Tax Arbitrage (Sections 13.2, 13.2.1).

    Exploit different tax treatments of dividends and capital gains across
    jurisdictions.  For example, a non-resident investor may face different
    withholding tax rates on dividends from the same stock depending on
    tax treaty provisions.

    The strategy identifies securities where the after-tax return differs
    significantly across jurisdictions and positions to capture the differential.

    Common setup:
    - Stock pays a dividend, withholding tax differs by country of ownership.
    - Around ex-dividend date: buy the stock in the lower-tax jurisdiction,
      sell in the higher-tax jurisdiction.

    Parameters
    ----------
    symbols : list[str]
        Stock/ETF symbols with cross-border listings.
    home_tax_rate : float
        Domestic withholding tax rate on dividends (default 0.15).
    foreign_tax_rate : float
        Foreign withholding tax rate (default 0.30).
    min_div_yield : float
        Minimum dividend yield to consider (default 0.02 = 2%).
    ex_date_lookback : int
        Days before ex-date to position (default 5).
    """

    name: str = "Cross-Border Tax Arb (13.2)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK, AssetClass.ETF]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        # Dividend data: kwargs["dividend_data"] = dict[str, dict] with
        # "div_yield", "ex_date", "amount", "home_listing", "foreign_listing"
        dividend_data: dict[str, DividendData] | None = kwargs.get("dividend_data")
        if not dividend_data:
            return signals

        for symbol in self.config.symbols:
            div_info = dividend_data.get(symbol, DividendData())
            div_yield = div_info.div_yield
            ex_date = div_info.ex_date
            home_listing = div_info.home_listing or symbol
            foreign_listing = div_info.foreign_listing
            amount = div_info.amount

            if div_yield < self.config.min_div_yield:
                continue

            if foreign_listing is None:
                continue

            # Tax differential
            home_after_tax = amount * (1.0 - self.config.home_tax_rate)
            foreign_after_tax = amount * (1.0 - self.config.foreign_tax_rate)
            tax_savings = home_after_tax - foreign_after_tax

            if tax_savings <= 0:
                continue

            # Check if near ex-date
            if ex_date is not None:
                days_to_ex = (ex_date - now).days
                if days_to_ex < 0 or days_to_ex > self.config.ex_date_lookback:
                    continue
            else:
                # No ex-date info; use div_yield signal
                pass

            df = data.get(symbol)
            if df is None or len(df) == 0:
                continue

            spot = float(df["Close"].iloc[-1])
            tax_yield_diff = tax_savings / spot if spot > 0 else 0

            strength = float(min(tax_yield_diff / 0.01, 1.0))

            # Buy in home jurisdiction, sell in foreign
            legs = [
                SignalLeg(
                    symbol=home_listing,
                    signal_type=SignalType.LONG,
                    ratio=1.0,
                    metadata={
                        "role": "home_buy",
                        "tax_rate": self.config.home_tax_rate,
                    },
                ),
                SignalLeg(
                    symbol=foreign_listing,
                    signal_type=SignalType.SHORT,
                    ratio=1.0,
                    metadata={
                        "role": "foreign_sell",
                        "tax_rate": self.config.foreign_tax_rate,
                    },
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
                        "strategy": "cross_border_tax_arb",
                        "div_yield": float(div_yield),
                        "tax_savings": float(tax_savings),
                        "tax_yield_diff": float(tax_yield_diff),
                        "home_tax_rate": self.config.home_tax_rate,
                        "foreign_tax_rate": self.config.foreign_tax_rate,
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=30,
            extra={"dividend_data": True},
        )

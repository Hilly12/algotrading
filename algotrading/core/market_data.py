"""Pydantic models for supplementary market data passed to strategies via kwargs."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class BondInfo(BaseModel):
    """Bond metadata for fixed income strategies."""

    model_config = ConfigDict(populate_by_name=True)

    price: float = 100.0
    duration: float = 0.0
    maturity: float = 0.0
    yield_: float = Field(default=0.0, alias="yield")
    coupon: float = 0.0
    convexity: float = 0.0
    rating: str = "BBB"
    spread: float | None = None
    z_spread: float | None = None
    credit_spread: float | None = None


class FundamentalData(BaseModel):
    """Stock fundamental data for value and factor strategies."""

    book_value: float = 0.0
    market_cap: float = 0.0
    earnings: float = 0.0
    cash_flow: float = 0.0
    dividends: float = 0.0
    sales: float = 0.0
    revenue: float = 0.0
    total_assets: float = 0.0


class ConvertibleInfo(BaseModel):
    """Convertible bond data for convertible arbitrage strategies."""

    delta: float | None = None
    conversion_ratio: float = 0.0
    bond_price: float | None = None
    parity: float | None = None
    premium: float | None = None
    coupon: float = 0.0
    credit_spread: float = 0.0
    underlying: str | None = None
    oas: float | None = None
    credit_rating_num: float = 5.0
    equity_vol: float = 0.3
    maturity: float = 5.0
    theoretical_oas: float | None = None


class MBSInfo(BaseModel):
    """MBS pool data for mortgage-backed securities strategies."""

    oas: float | None = None
    cpr: float = 0.0
    effective_duration: float = 5.0
    coupon: float = 0.0


class TrancheData(BaseModel):
    """CDO tranche data for structured credit strategies."""

    equity_spread: float = 0.0
    equity_delta: float = 5.0
    index_spread: float = 0.0
    tranche_notional: float = 10_000_000.0
    tranche_spread: float = 0.0
    tranche_delta: float = 1.0
    long_tranche_spread: float = 0.0
    long_tranche_delta: float = 1.0
    short_tranche_spread: float = 0.0
    short_tranche_delta: float = 1.0
    name_deltas: dict[str, float] = Field(default_factory=dict)
    cds_spreads: dict[str, float] = Field(default_factory=dict)


class Deal(BaseModel):
    """M&A deal information for merger arbitrage strategies."""

    target: str = ""
    acquirer: str = ""
    offer_price: float = 0.0
    exchange_ratio: float | None = None
    deal_type: str = "cash"
    expected_close_date: datetime | None = None
    deal_probability: float = 0.85


class Announcement(BaseModel):
    """Economic announcement data for macro announcement strategies."""

    name: str = ""
    release_time: datetime | None = None
    consensus: float | None = None
    actual: float | None = None
    prior: float | None = None


class InflationData(BaseModel):
    """Inflation metrics for macro inflation hedge strategies."""

    breakeven_rate: float | None = None
    breakeven_change: float | None = None
    cpi_yoy: float | None = None
    cpi_momentum: float | None = None


class InflationForecast(BaseModel):
    """Inflation forecast data for inflation swap strategies."""

    cpi_trend: float | None = None
    survey_expectation: float | None = None
    commodity_signal: float | None = None


class DividendData(BaseModel):
    """Dividend data for tax arbitrage strategies."""

    div_yield: float = 0.0
    ex_date: datetime | None = None
    amount: float = 0.0
    home_listing: str | None = None
    foreign_listing: str | None = None


class MacroIndicators(BaseModel):
    """Macroeconomic indicators for macro momentum strategies."""

    gdp_growth: float | list[float] | None = None
    pmi: float | list[float] | None = None
    unemployment: float | list[float] | None = None
    trade_balance: float | list[float] | None = None
    industrial_production: float | list[float] | None = None

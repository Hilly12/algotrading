"""Shared types and enumerations for the algotrading library."""

from __future__ import annotations

from datetime import datetime
from enum import Enum, auto

import pandas as pd
from pydantic import BaseModel, Field


class AssetClass(str, Enum):
    STOCK = "stock"
    OPTION = "option"
    ETF = "etf"
    FUTURE = "future"
    FOREX = "forex"
    CRYPTO = "crypto"
    BOND = "bond"
    INDEX = "index"
    COMMODITY = "commodity"
    VOLATILITY = "volatility"
    SWAP = "swap"
    CONVERTIBLE = "convertible"
    STRUCTURED = "structured"


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class OrderType(str, Enum):
    MARKET = "market"
    LIMIT = "limit"
    STOP = "stop"
    STOP_LIMIT = "stop_limit"


class OrderStatus(str, Enum):
    PENDING = "pending"
    SUBMITTED = "submitted"
    PARTIAL = "partial"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class Timeframe(str, Enum):
    MINUTE_1 = "1m"
    MINUTE_5 = "5m"
    MINUTE_15 = "15m"
    MINUTE_30 = "30m"
    HOUR_1 = "1h"
    HOUR_4 = "4h"
    DAILY = "1d"
    WEEKLY = "1wk"
    MONTHLY = "1mo"


class Asset(BaseModel):
    symbol: str
    asset_class: AssetClass
    exchange: str = ""
    currency: str = "USD"

    # Options-specific
    underlying: str | None = None
    strike: float | None = None
    expiry: datetime | None = None
    option_type: str | None = None  # "call" or "put"

    # Futures-specific
    contract_month: str | None = None
    multiplier: float = 1.0

    def __hash__(self) -> int:
        return hash(self.symbol)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Asset):
            return self.symbol == other.symbol
        return NotImplemented


class Bar(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    vwap: float | None = None


class Tick(BaseModel):
    timestamp: datetime
    bid: float
    ask: float
    bid_size: float = 0.0
    ask_size: float = 0.0
    last: float | None = None
    last_size: float | None = None


class OptionQuote(BaseModel):
    symbol: str
    underlying: str
    strike: float
    expiry: datetime
    option_type: str  # "call" or "put"
    bid: float = 0.0
    ask: float = 0.0
    last: float = 0.0
    volume: int = 0
    open_interest: int = 0
    implied_vol: float | None = None
    delta: float | None = None
    gamma: float | None = None
    theta: float | None = None
    vega: float | None = None


class OptionChain(BaseModel):
    underlying: str
    timestamp: datetime
    quotes: list[OptionQuote] = Field(default_factory=list)

    def calls(self) -> list[OptionQuote]:
        return [q for q in self.quotes if q.option_type == "call"]

    def puts(self) -> list[OptionQuote]:
        return [q for q in self.quotes if q.option_type == "put"]

    def at_strike(self, strike: float, option_type: str | None = None) -> list[OptionQuote]:
        result = [q for q in self.quotes if q.strike == strike]
        if option_type:
            result = [q for q in result if q.option_type == option_type]
        return result

    def nearest_strike(self, price: float, option_type: str) -> OptionQuote | None:
        candidates = self.calls() if option_type == "call" else self.puts()
        if not candidates:
            return None
        return min(candidates, key=lambda q: abs(q.strike - price))


class OrderBook(BaseModel):
    symbol: str
    timestamp: datetime
    bids: list[tuple[float, float]] = Field(default_factory=list)  # (price, size)
    asks: list[tuple[float, float]] = Field(default_factory=list)

    @property
    def best_bid(self) -> float | None:
        return self.bids[0][0] if self.bids else None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0][0] if self.asks else None

    @property
    def mid_price(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None:
            return (self.best_bid + self.best_ask) / 2
        return None

    @property
    def spread(self) -> float | None:
        if self.best_bid is not None and self.best_ask is not None:
            return self.best_ask - self.best_bid
        return None

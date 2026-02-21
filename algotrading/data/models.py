"""Data models for the data layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import pandas as pd


@dataclass
class MarketData:
    """Container for all market data needed by strategies."""

    bars: dict[str, pd.DataFrame] = field(default_factory=dict)
    option_chains: dict[str, Any] = field(default_factory=dict)
    order_books: dict[str, Any] = field(default_factory=dict)
    fundamentals: dict[str, dict] = field(default_factory=dict)
    timestamp: datetime | None = None

    def get_latest_prices(self) -> dict[str, float]:
        """Get the most recent close price for each symbol."""
        prices = {}
        for symbol, df in self.bars.items():
            if not df.empty:
                prices[symbol] = float(df["Close"].iloc[-1])
        return prices

    def get_bars(self, symbol: str) -> pd.DataFrame:
        return self.bars.get(symbol, pd.DataFrame())

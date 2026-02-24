"""Abstract base class for data providers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd

from ..core.types import OptionChain, OrderBook, Timeframe


class DataProvider(ABC):
    """Abstract interface for market data providers.

    Implement this for any data source: Yahoo Finance, Polygon, broker feeds, CSV files, etc.
    """

    @abstractmethod
    def get_bars(
        self,
        symbol: str,
        timeframe: Timeframe = Timeframe.DAILY,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """Fetch OHLCV bars for a symbol.

        Returns DataFrame with columns: Open, High, Low, Close, Volume
        and a DatetimeIndex.
        """

    @abstractmethod
    def get_multiple_bars(
        self,
        symbols: list[str],
        timeframe: Timeframe = Timeframe.DAILY,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Fetch OHLCV bars for multiple symbols."""

    def get_option_chain(
        self, symbol: str, expiry: datetime | None = None
    ) -> OptionChain | None:
        """Fetch option chain. Override if provider supports options data."""
        return None

    def get_order_book(self, symbol: str) -> OrderBook | None:
        """Fetch order book. Override if provider supports L2 data."""
        return None

    def get_fundamentals(self, symbol: str) -> dict:
        """Fetch fundamental data. Override if provider supports it."""
        return {}

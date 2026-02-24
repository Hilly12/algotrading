"""Abstract base class for brokers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from .models import AccountInfo, Fill, Order


class Broker(ABC):
    """Abstract interface for broker implementations.

    Implement this for Interactive Brokers, Alpaca, or any other broker.
    The simulated broker implements this for backtesting.
    """

    @abstractmethod
    def submit_order(self, order: Order) -> str:
        """Submit an order. Returns order ID."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an open order. Returns True if successful."""

    @abstractmethod
    def get_open_orders(self) -> list[Order]:
        """Get all open orders."""

    @abstractmethod
    def get_fills(self, since: datetime | None = None) -> list[Fill]:
        """Get fills since a given time."""

    @abstractmethod
    def get_account(self) -> AccountInfo:
        """Get account information."""

    def on_bar(
        self,
        symbol: str,
        open: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        timestamp: datetime,
    ) -> list[Fill]:
        """Process a new bar — used by simulated broker to check limit/stop orders.
        Live brokers can ignore this."""
        return []

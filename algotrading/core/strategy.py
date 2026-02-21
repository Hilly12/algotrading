"""Base strategy abstract class."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .signal import Signal
from .types import AssetClass, Timeframe


@dataclass
class DataRequirements:
    """Declares what data a strategy needs."""

    symbols: list[str] = field(default_factory=list)
    timeframe: Timeframe = Timeframe.DAILY
    lookback_days: int = 252  # 1 year of trading days
    need_options_chain: bool = False
    need_order_book: bool = False
    need_fundamentals: bool = False
    extra: dict[str, Any] = field(default_factory=dict)


class Strategy(ABC):
    """Base class for all trading strategies.

    Every strategy must implement:
    - name: human-readable name
    - asset_classes: which asset classes this strategy trades
    - generate_signals(): produce trading signals from data
    - required_data(): declare data needs
    """

    name: str = "Unnamed Strategy"
    asset_classes: list[AssetClass] = []

    def __init__(self, **params: Any) -> None:
        self.params = params
        for key, value in params.items():
            setattr(self, key, value)

    @abstractmethod
    def generate_signals(self, data: dict[str, pd.DataFrame], **kwargs: Any) -> list[Signal]:
        """Produce trading signals from market data.

        Args:
            data: dict mapping symbol -> DataFrame with OHLCV columns.
                  Index is DatetimeIndex.
            **kwargs: Additional data (options chains, order books, etc.)

        Returns:
            List of Signal objects.
        """

    @abstractmethod
    def required_data(self) -> DataRequirements:
        """Declare what data this strategy needs."""

    def on_fill(self, symbol: str, quantity: float, price: float) -> None:
        """Called when an order is filled. Override for stateful strategies."""

    def on_bar(self, symbol: str, bar: pd.Series) -> None:
        """Called on each new bar. Override for event-driven strategies."""

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name!r}, params={self.params})"

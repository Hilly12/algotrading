"""Base strategy abstract class."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from .base_config import Config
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


class Strategy[ConfigT: Config](ABC):
    """Base class for all trading strategies.

    Every strategy must implement:
    - name: human-readable name
    - asset_classes: which asset classes this strategy trades
    - generate_signals(): produce trading signals from data
    - required_data(): declare data needs

    Subclasses parameterize the generic: ``class Foo(Strategy[FooConfig])``.
    The inherited ``__init__`` accepts and validates the typed config.
    """

    name: str = "Unnamed Strategy"
    asset_classes: list[AssetClass] = []

    def __init__(self, config: ConfigT) -> None:
        expected = self._config_type()
        if expected is None:
            raise TypeError(
                f"{type(self).__name__} is not parameterized with a Config type."
            )
        if not isinstance(config, expected):
            raise TypeError(
                f"{type(self).__name__} expects {expected.__name__}, "
                f"got {type(config).__name__}"
            )
        self._config = config

    @classmethod
    def _config_type(cls) -> type[Config] | None:
        """Extract the concrete Config type from the generic parameter."""
        for base in getattr(cls, "__orig_bases__", ()):
            origin = getattr(base, "__origin__", None)
            if origin is Strategy:
                args = getattr(base, "__args__", ())
                if args:
                    if not isinstance(args[0], type) or not issubclass(args[0], Config):
                        raise TypeError(
                            f"{cls.__name__} expects a Config type, "
                            f"got {args[0].__name__} ({args[0]})"
                        )
                    return args[0]
        return None

    @property
    def config(self) -> ConfigT:
        return self._config

    @abstractmethod
    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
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
        return f"{self.__class__.__name__}(name={self.name!r}, config={self.config})"

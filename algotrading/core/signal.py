"""Trading signal types."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel


class SignalType(str, Enum):
    LONG = "long"
    SHORT = "short"
    EXIT = "exit"
    EXIT_LONG = "exit_long"
    EXIT_SHORT = "exit_short"


class Signal(BaseModel):
    """A trading signal produced by a strategy."""

    timestamp: datetime
    symbol: str
    signal_type: SignalType
    strength: float = 1.0  # 0 to 1, how confident the signal is
    target_weight: float | None = None  # target portfolio weight, if applicable
    target_quantity: float | None = None  # specific quantity to trade
    price_target: float | None = None  # limit price, if applicable
    stop_loss: float | None = None
    take_profit: float | None = None
    metadata: dict = {}  # strategy-specific data

    # Multi-leg support (options strategies, pairs, etc.)
    legs: list[SignalLeg] | None = None


class SignalLeg(BaseModel):
    """A leg of a multi-leg signal (e.g., options spread)."""

    symbol: str
    signal_type: SignalType
    ratio: float = 1.0  # e.g., 2 for 2:1 ratio spread
    price_target: float | None = None
    metadata: dict = {}

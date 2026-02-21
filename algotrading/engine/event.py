"""Event types for the event-driven engine."""

from __future__ import annotations

from datetime import datetime
from enum import Enum, auto

from pydantic import BaseModel

from ..broker.models import Fill, Order
from ..core.signal import Signal


class EventType(str, Enum):
    MARKET_DATA = "market_data"
    SIGNAL = "signal"
    ORDER = "order"
    FILL = "fill"


class MarketDataEvent(BaseModel):
    type: EventType = EventType.MARKET_DATA
    timestamp: datetime
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


class SignalEvent(BaseModel):
    type: EventType = EventType.SIGNAL
    signal: Signal


class OrderEvent(BaseModel):
    type: EventType = EventType.ORDER
    order: Order


class FillEvent(BaseModel):
    type: EventType = EventType.FILL
    fill: Fill

"""Broker order and fill models."""

from __future__ import annotations

from datetime import datetime
from uuid import uuid4

from pydantic import BaseModel, Field

from ..core.types import AssetClass, OrderStatus, OrderType, Side


class Order(BaseModel):
    """An order to be submitted to a broker."""

    id: str = Field(default_factory=lambda: str(uuid4())[:8])
    timestamp: datetime = Field(default_factory=datetime.now)
    symbol: str
    side: Side
    quantity: float
    order_type: OrderType = OrderType.MARKET
    limit_price: float | None = None
    stop_price: float | None = None
    asset_class: AssetClass = AssetClass.STOCK
    status: OrderStatus = OrderStatus.PENDING
    strategy_name: str = ""


class Fill(BaseModel):
    """A fill (execution) from a broker."""

    order_id: str
    timestamp: datetime
    symbol: str
    side: Side
    quantity: float
    price: float
    commission: float = 0.0
    asset_class: AssetClass = AssetClass.STOCK


class AccountInfo(BaseModel):
    """Broker account information."""

    equity: float = 0.0
    cash: float = 0.0
    buying_power: float = 0.0
    margin_used: float = 0.0
    unrealized_pnl: float = 0.0
    realized_pnl: float = 0.0

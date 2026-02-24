"""Position and trade tracking."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from .types import AssetClass, Side


class Trade(BaseModel):
    """A completed trade (fill)."""

    timestamp: datetime
    symbol: str
    side: Side
    quantity: float
    price: float
    commission: float = 0.0
    asset_class: AssetClass = AssetClass.STOCK

    @property
    def cost(self) -> float:
        sign = 1.0 if self.side == Side.BUY else -1.0
        return sign * self.quantity * self.price + self.commission


class Position(BaseModel):
    """An open position in a single instrument."""

    symbol: str
    quantity: float = 0.0
    avg_entry_price: float = 0.0
    realized_pnl: float = 0.0
    commission_paid: float = 0.0
    asset_class: AssetClass = AssetClass.STOCK
    trades: list[Trade] = Field(default_factory=list)

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0

    @property
    def is_flat(self) -> bool:
        return self.quantity == 0

    @property
    def market_value(self) -> float:
        return self.quantity * self.avg_entry_price

    def unrealized_pnl(self, current_price: float) -> float:
        return self.quantity * (current_price - self.avg_entry_price)

    def total_pnl(self, current_price: float) -> float:
        return (
            self.realized_pnl
            + self.unrealized_pnl(current_price)
            - self.commission_paid
        )

    def update(self, trade: Trade) -> None:
        """Update position with a new trade."""
        self.trades.append(trade)
        self.commission_paid += trade.commission

        new_qty = trade.quantity if trade.side == Side.BUY else -trade.quantity

        if self.is_flat:
            self.quantity = new_qty
            self.avg_entry_price = trade.price
        elif (self.is_long and trade.side == Side.BUY) or (
            self.is_short and trade.side == Side.SELL
        ):
            # Adding to position
            total_cost = self.quantity * self.avg_entry_price + new_qty * trade.price
            self.quantity += new_qty
            if self.quantity != 0:
                self.avg_entry_price = total_cost / self.quantity
        else:
            # Reducing or reversing position
            close_qty = min(abs(new_qty), abs(self.quantity))
            self.realized_pnl += (
                close_qty
                * (trade.price - self.avg_entry_price)
                * (1 if self.is_long else -1)
            )
            self.quantity += new_qty
            if (self.is_long and new_qty < -abs(self.quantity - new_qty)) or (
                self.is_short and new_qty > abs(self.quantity - new_qty)
            ):
                # Reversed - new avg entry price is the trade price
                self.avg_entry_price = trade.price

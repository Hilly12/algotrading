"""Simulated broker for backtesting."""

from __future__ import annotations

from datetime import datetime

from ..core.risk import RiskManager
from .base import Broker
from .models import AccountInfo, Fill, Order
from ..core.types import OrderStatus, OrderType, Side


class SimulatedBroker(Broker):
    """A simulated broker that executes orders against historical data.

    Supports market, limit, and stop orders. Applies configurable
    slippage and commission.
    """

    def __init__(
        self,
        cash: float = 100_000.0,
        commission_per_share: float = 0.001,
        commission_per_contract: float = 0.65,
        slippage_bps: float = 5.0,
    ) -> None:
        self.cash = cash
        self.initial_cash = cash
        self.commission_per_share = commission_per_share
        self.commission_per_contract = commission_per_contract
        self.slippage_bps = slippage_bps
        self._open_orders: list[Order] = []
        self._fills: list[Fill] = []
        self._positions: dict[str, float] = {}  # symbol -> quantity

    def submit_order(self, order: Order) -> str:
        order.status = OrderStatus.SUBMITTED
        if order.order_type == OrderType.MARKET:
            # Market orders are filled on next bar via on_bar()
            self._open_orders.append(order)
        else:
            self._open_orders.append(order)
        return order.id

    def cancel_order(self, order_id: str) -> bool:
        for i, order in enumerate(self._open_orders):
            if order.id == order_id:
                order.status = OrderStatus.CANCELLED
                self._open_orders.pop(i)
                return True
        return False

    def get_open_orders(self) -> list[Order]:
        return list(self._open_orders)

    def get_fills(self, since: datetime | None = None) -> list[Fill]:
        if since:
            return [f for f in self._fills if f.timestamp >= since]
        return list(self._fills)

    def get_account(self) -> AccountInfo:
        return AccountInfo(
            equity=self.cash,  # simplified; real M2M needs prices
            cash=self.cash,
            buying_power=self.cash,
        )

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
        """Check pending orders against this bar and fill if conditions met."""
        fills = []
        remaining_orders = []

        for order in self._open_orders:
            if order.symbol != symbol:
                remaining_orders.append(order)
                continue

            fill = self._try_fill(order, open, high, low, close, timestamp)
            if fill:
                fills.append(fill)
                order.status = OrderStatus.FILLED
            else:
                remaining_orders.append(order)

        self._open_orders = remaining_orders

        for fill in fills:
            self._fills.append(fill)
            self._update_cash_and_positions(fill)

        return fills

    def _try_fill(
        self,
        order: Order,
        bar_open: float,
        bar_high: float,
        bar_low: float,
        bar_close: float,
        timestamp: datetime,
    ) -> Fill | None:
        fill_price: float | None = None

        if order.order_type == OrderType.MARKET:
            fill_price = bar_open

        elif order.order_type == OrderType.LIMIT:
            if order.limit_price is None:
                return None
            if order.side == Side.BUY and bar_low <= order.limit_price:
                fill_price = min(order.limit_price, bar_open)
            elif order.side == Side.SELL and bar_high >= order.limit_price:
                fill_price = max(order.limit_price, bar_open)

        elif order.order_type == OrderType.STOP:
            if order.stop_price is None:
                return None
            if order.side == Side.BUY and bar_high >= order.stop_price:
                fill_price = max(order.stop_price, bar_open)
            elif order.side == Side.SELL and bar_low <= order.stop_price:
                fill_price = min(order.stop_price, bar_open)

        elif order.order_type == OrderType.STOP_LIMIT:
            if order.stop_price is None or order.limit_price is None:
                return None
            if order.side == Side.BUY and bar_high >= order.stop_price:
                if bar_low <= order.limit_price:
                    fill_price = min(order.limit_price, max(order.stop_price, bar_open))
            elif order.side == Side.SELL and bar_low <= order.stop_price:
                if bar_high >= order.limit_price:
                    fill_price = max(order.limit_price, min(order.stop_price, bar_open))

        if fill_price is None:
            return None

        # Apply slippage
        slippage = fill_price * self.slippage_bps / 10_000
        if order.side == Side.BUY:
            fill_price += slippage
        else:
            fill_price -= slippage

        # Calculate commission
        is_option = order.asset_class.value == "option"
        if is_option:
            commission = order.quantity * self.commission_per_contract
        else:
            commission = order.quantity * self.commission_per_share

        return Fill(
            order_id=order.id,
            timestamp=timestamp,
            symbol=order.symbol,
            side=order.side,
            quantity=order.quantity,
            price=round(fill_price, 4),
            commission=round(commission, 4),
            asset_class=order.asset_class,
        )

    def _update_cash_and_positions(self, fill: Fill) -> None:
        current_qty = self._positions.get(fill.symbol, 0.0)
        if fill.side == Side.BUY:
            self.cash -= fill.quantity * fill.price + fill.commission
            self._positions[fill.symbol] = current_qty + fill.quantity
        else:
            self.cash += fill.quantity * fill.price - fill.commission
            self._positions[fill.symbol] = current_qty - fill.quantity

    def reset(self) -> None:
        self.cash = self.initial_cash
        self._open_orders.clear()
        self._fills.clear()
        self._positions.clear()

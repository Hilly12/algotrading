"""Portfolio management for multi-strategy orchestration."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from .position import Position, Trade
from .types import Side


class Portfolio:
    """Tracks positions, cash, and P&L across all strategies."""

    def __init__(self, initial_cash: float = 100_000.0) -> None:
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.positions: dict[str, Position] = {}
        self.closed_trades: list[Trade] = []
        self._equity_curve: list[tuple[datetime, float]] = []

    @property
    def equity(self) -> float:
        return self.cash + sum(
            pos.quantity * pos.avg_entry_price for pos in self.positions.values()
        )

    def mark_to_market(self, prices: dict[str, float]) -> float:
        """Calculate total portfolio value at current market prices."""
        mtm = self.cash
        for symbol, pos in self.positions.items():
            if symbol in prices:
                mtm += pos.quantity * prices[symbol]
            else:
                mtm += pos.quantity * pos.avg_entry_price
        return mtm

    def record_equity(self, timestamp: datetime, prices: dict[str, float]) -> None:
        """Snapshot current equity for the equity curve."""
        self._equity_curve.append((timestamp, self.mark_to_market(prices)))

    def get_equity_curve(self) -> pd.Series:
        """Return the equity curve as a pandas Series."""
        if not self._equity_curve:
            return pd.Series(dtype=float)
        timestamps, values = zip(*self._equity_curve)
        return pd.Series(values, index=pd.DatetimeIndex(timestamps), name="equity")

    def process_trade(self, trade: Trade) -> None:
        """Update portfolio state with a new trade."""
        if trade.symbol not in self.positions:
            self.positions[trade.symbol] = Position(
                symbol=trade.symbol, asset_class=trade.asset_class
            )

        position = self.positions[trade.symbol]
        position.update(trade)

        # Update cash
        if trade.side == Side.BUY:
            self.cash -= trade.quantity * trade.price + trade.commission
        else:
            self.cash += trade.quantity * trade.price - trade.commission

        # Clean up flat positions
        if position.is_flat:
            self.closed_trades.extend(position.trades)

    def get_position(self, symbol: str) -> Position | None:
        pos = self.positions.get(symbol)
        if pos and not pos.is_flat:
            return pos
        return None

    def get_all_positions(self) -> dict[str, Position]:
        return {s: p for s, p in self.positions.items() if not p.is_flat}

    def total_realized_pnl(self) -> float:
        return sum(pos.realized_pnl for pos in self.positions.values())

    def total_unrealized_pnl(self, prices: dict[str, float]) -> float:
        total = 0.0
        for symbol, pos in self.positions.items():
            if not pos.is_flat and symbol in prices:
                total += pos.unrealized_pnl(prices[symbol])
        return total

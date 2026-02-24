"""Live trading engine."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Callable

from ..broker.base import Broker
from ..broker.models import Order
from ..core.portfolio import Portfolio
from ..core.position import Trade
from ..core.risk import RiskLimits, RiskManager
from ..core.signal import Signal, SignalType
from ..core.strategy import Strategy
from ..core.types import OrderType, Side
from ..data.base import DataProvider

logger = logging.getLogger(__name__)


class LiveTrader:
    """Live trading engine that runs strategies against real market data.

    Uses the same strategy interface as the backtester, so strategies
    can be developed and tested in backtesting mode and deployed live
    without code changes.
    """

    def __init__(
        self,
        strategy: Strategy,
        data_provider: DataProvider,
        broker: Broker,
        initial_cash: float = 100_000.0,
        risk_limits: RiskLimits | None = None,
        poll_interval_seconds: float = 60.0,
        on_signal: Callable[[Signal], None] | None = None,
        on_trade: Callable[[Trade], None] | None = None,
        paper_mode: bool = True,
    ) -> None:
        self.strategy = strategy
        self.data_provider = data_provider
        self.broker = broker
        self.portfolio = Portfolio(initial_cash=initial_cash)
        self.risk_manager = RiskManager(risk_limits or RiskLimits())
        self.poll_interval = poll_interval_seconds
        self.on_signal = on_signal
        self.on_trade = on_trade
        self.paper_mode = paper_mode
        self._running = False
        self._signals: list[Signal] = []

    async def run(self) -> None:
        """Start the live trading loop."""
        self._running = True
        logger.info(
            "Starting live trader: strategy=%s, paper_mode=%s",
            self.strategy.name,
            self.paper_mode,
        )

        req = self.strategy.required_data()

        while self._running:
            try:
                await self._tick(req)
            except Exception as e:
                logger.error("Error in trading loop: %s", e, exc_info=True)

            await asyncio.sleep(self.poll_interval)

    async def _tick(self, req) -> None:
        """Single iteration of the trading loop."""
        now = datetime.now()

        # Fetch latest data
        data = self.data_provider.get_multiple_bars(
            symbols=req.symbols,
            timeframe=req.timeframe,
        )

        if not data:
            logger.warning("No data received for symbols: %s", req.symbols)
            return

        current_prices = {}
        for symbol, df in data.items():
            if not df.empty:
                current_prices[symbol] = float(df["Close"].iloc[-1])

        # Process any recent fills
        fills = self.broker.get_fills(since=None)
        for fill in fills:
            trade = Trade(
                timestamp=fill.timestamp,
                symbol=fill.symbol,
                side=fill.side,
                quantity=fill.quantity,
                price=fill.price,
                commission=fill.commission,
            )
            self.portfolio.process_trade(trade)
            if self.on_trade:
                self.on_trade(trade)

        # Generate signals
        try:
            signals = self.strategy.generate_signals(data)
        except Exception as e:
            logger.error("Strategy signal generation failed: %s", e)
            return

        for signal in signals:
            signal.timestamp = now

            # Validate through risk manager
            validated = self.risk_manager.validate_signal(
                signal, self.portfolio, current_prices
            )
            if validated is None:
                logger.info("Signal rejected by risk manager: %s", signal)
                continue

            self._signals.append(validated)
            if self.on_signal:
                self.on_signal(validated)

            logger.info(
                "Signal: %s %s (strength=%.2f)",
                validated.signal_type.value,
                validated.symbol,
                validated.strength,
            )

            if self.paper_mode:
                logger.info("[PAPER] Would submit order for %s", validated.symbol)
                continue

            # Convert to orders and submit
            orders = self._signal_to_orders(validated, current_prices)
            for order in orders:
                order_id = self.broker.submit_order(order)
                logger.info(
                    "Order submitted: %s %s %s qty=%.2f (id=%s)",
                    order.side.value,
                    order.symbol,
                    order.order_type.value,
                    order.quantity,
                    order_id,
                )

        # Record equity
        self.portfolio.record_equity(now, current_prices)

    def _signal_to_orders(
        self, signal: Signal, current_prices: dict[str, float]
    ) -> list[Order]:
        """Convert signal to orders — same logic as backtester."""
        orders: list[Order] = []
        price = current_prices.get(signal.symbol, 0)

        if signal.signal_type in (SignalType.LONG, SignalType.SHORT):
            side = Side.BUY if signal.signal_type == SignalType.LONG else Side.SELL
            qty = signal.target_quantity
            if qty is None and signal.target_weight is not None and price > 0:
                equity = self.portfolio.mark_to_market(current_prices)
                qty = abs(signal.target_weight * equity / price)
            if qty is None or qty <= 0:
                return orders

            order = Order(
                symbol=signal.symbol,
                side=side,
                quantity=round(qty, 2),
                order_type=OrderType.MARKET,
                strategy_name=self.strategy.name,
            )
            orders.append(order)

        elif signal.signal_type in (
            SignalType.EXIT,
            SignalType.EXIT_LONG,
            SignalType.EXIT_SHORT,
        ):
            pos = self.portfolio.get_position(signal.symbol)
            if pos is not None:
                side = Side.SELL if pos.is_long else Side.BUY
                orders.append(
                    Order(
                        symbol=signal.symbol,
                        side=side,
                        quantity=abs(pos.quantity),
                        order_type=OrderType.MARKET,
                        strategy_name=self.strategy.name,
                    )
                )

        return orders

    def stop(self) -> None:
        """Stop the live trading loop."""
        self._running = False
        logger.info("Live trader stopped.")

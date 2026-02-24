"""Example: Live Trading Setup (Paper Mode).

Demonstrates how to set up a strategy for live trading using the
same strategy interface as backtesting. Starts in paper mode by default.

To connect a real broker, implement the Broker interface for your
broker (e.g., Interactive Brokers, Alpaca) and pass it in.
"""

import asyncio
import logging

from algotrading import (
    LiveTrader,
    RiskLimits,
    Signal,
    SimulatedBroker,
    YahooDataProvider,
)
from algotrading.core.position import Trade
from algotrading.strategies.stocks.moving_average import (
    TwoMAStrategy,
    TwoMAStrategyConfig,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)


def on_signal(signal: Signal):
    """Callback when a signal is generated."""
    print(
        f"  SIGNAL: {signal.signal_type.value} {signal.symbol} "
        f"(strength={signal.strength:.2f})"
    )


def on_trade(trade: Trade):
    """Callback when a trade is executed."""
    print(
        f"  TRADE: {trade.side.value} {trade.quantity} {trade.symbol} "
        f"@ ${trade.price:.2f}"
    )


async def main():
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA"]

    config = TwoMAStrategyConfig(
        symbols=symbols,
        fast_window=20,
        slow_window=50,
    )
    strategy = TwoMAStrategy(config)

    data_provider = YahooDataProvider()

    # For live trading, replace SimulatedBroker with your real broker:
    # from my_broker_adapter import MyBrokerAdapter
    # broker = MyBrokerAdapter(api_key="...", secret="...")
    broker = SimulatedBroker(cash=100_000)

    risk_limits = RiskLimits(
        max_position_size=0.1,
        max_drawdown=0.15,
        max_open_positions=10,
    )

    trader = LiveTrader(
        strategy=strategy,
        data_provider=data_provider,
        broker=broker,
        initial_cash=100_000,
        risk_limits=risk_limits,
        poll_interval_seconds=60,  # check every minute
        on_signal=on_signal,
        on_trade=on_trade,
        paper_mode=True,  # set to False for real trading
    )

    print("Starting live trader in PAPER mode...")
    print(f"Strategy: {strategy.name}")
    print(f"Symbols: {symbols}")
    print("Poll interval: 60 seconds")
    print("Press Ctrl+C to stop.\n")

    try:
        await trader.run()
    except KeyboardInterrupt:
        trader.stop()
        print("\nTrader stopped.")

        equity_curve = trader.portfolio.get_equity_curve()
        if not equity_curve.empty:
            print(f"Final equity: ${equity_curve.iloc[-1]:,.2f}")


if __name__ == "__main__":
    asyncio.run(main())

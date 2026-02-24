"""Event-driven backtesting engine."""

from __future__ import annotations

from datetime import datetime

import pandas as pd

from ..broker.models import Order
from ..broker.simulated import SimulatedBroker
from ..core.portfolio import Portfolio
from ..core.position import Trade
from ..core.risk import RiskLimits, RiskManager
from ..core.signal import Signal, SignalType
from ..core.strategy import Strategy
from ..core.types import OrderType, Side
from ..data.base import DataProvider
from .metrics import PerformanceMetrics, compute_metrics


class BacktestResult:
    """Results from a backtest run."""

    def __init__(
        self,
        equity_curve: pd.Series,
        trades: list[Trade],
        metrics: PerformanceMetrics,
        signals: list[Signal],
        portfolio: Portfolio,
    ) -> None:
        self.equity_curve = equity_curve
        self.trades = trades
        self.metrics = metrics
        self.signals = signals
        self.portfolio = portfolio

    def summary(self) -> str:
        return self.metrics.summary()

    def plot(self, benchmark: pd.Series | None = None) -> None:
        """Plot equity curve and drawdown."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(
            2, 1, figsize=(12, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
        )

        # Equity curve
        ax1 = axes[0]
        ax1.plot(
            self.equity_curve.index,
            self.equity_curve.values,
            label="Strategy",
            linewidth=1.5,
        )
        if benchmark is not None:
            # Normalize benchmark to same starting value
            norm_bench = benchmark / benchmark.iloc[0] * self.equity_curve.iloc[0]
            ax1.plot(
                norm_bench.index,
                norm_bench.values,
                label="Benchmark",
                linewidth=1,
                alpha=0.7,
            )
        ax1.set_ylabel("Portfolio Value ($)")
        ax1.set_title("Backtest Results")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Drawdown
        ax2 = axes[1]
        returns = self.equity_curve.pct_change().dropna()
        cumulative = (1 + returns).cumprod()
        drawdown = (cumulative / cumulative.cummax() - 1) * 100
        ax2.fill_between(drawdown.index, drawdown.values, 0, alpha=0.4, color="red")
        ax2.set_ylabel("Drawdown (%)")
        ax2.set_xlabel("Date")
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()


class Backtester:
    """Event-driven backtesting engine.

    Replays historical data bar-by-bar, feeds it to a strategy,
    processes signals through risk management, and executes via
    a simulated broker.
    """

    def __init__(
        self,
        strategy: Strategy,
        data_provider: DataProvider,
        initial_cash: float = 100_000.0,
        risk_limits: RiskLimits | None = None,
        commission_per_share: float = 0.001,
        slippage_bps: float = 5.0,
    ) -> None:
        self.strategy = strategy
        self.data_provider = data_provider
        self.initial_cash = initial_cash
        self.risk_limits = risk_limits or RiskLimits()
        self.risk_limits.commission_per_share = commission_per_share
        self.risk_limits.slippage_bps = slippage_bps

        self.broker = SimulatedBroker(
            cash=initial_cash,
            commission_per_share=commission_per_share,
            slippage_bps=slippage_bps,
        )
        self.portfolio = Portfolio(initial_cash=initial_cash)
        self.risk_manager = RiskManager(self.risk_limits)

    def run(
        self,
        start: datetime | None = None,
        end: datetime | None = None,
        benchmark_symbol: str | None = None,
    ) -> BacktestResult:
        """Run the backtest.

        Args:
            start: Backtest start date.
            end: Backtest end date.
            benchmark_symbol: Symbol for benchmark comparison (e.g., "SPY").
        """
        req = self.strategy.required_data()

        # Fetch data
        data = self.data_provider.get_multiple_bars(
            symbols=req.symbols,
            timeframe=req.timeframe,
            start=start,
            end=end,
        )

        if not data:
            raise ValueError(
                "No data available for the specified symbols and date range."
            )

        # Build unified date index from all symbols
        all_dates: set[datetime] = set()
        for df in data.values():
            all_dates.update(df.index.tolist())
        dates = sorted(all_dates)

        # Fetch benchmark if requested
        benchmark_curve = None
        if benchmark_symbol:
            bench_df = self.data_provider.get_bars(
                benchmark_symbol, req.timeframe, start, end
            )
            if not bench_df.empty:
                benchmark_curve = bench_df["Close"]

        all_signals: list[Signal] = []
        all_trades: list[Trade] = []
        lookback = req.lookback_days

        # Main event loop: iterate through each date
        for i, date in enumerate(dates):
            # Build windowed data for this point in time
            window_data = {}
            current_prices = {}
            for symbol, df in data.items():
                mask = df.index <= date
                window = df[mask].tail(lookback)
                if not window.empty:
                    window_data[symbol] = window
                    current_prices[symbol] = float(window["Close"].iloc[-1])

            if not window_data:
                continue

            # Process pending orders from previous bar
            for symbol, price_df in window_data.items():
                if len(price_df) < 1:
                    continue
                row = price_df.iloc[-1]
                fills = self.broker.on_bar(
                    symbol=symbol,
                    open=float(row["Open"]),
                    high=float(row["High"]),
                    low=float(row["Low"]),
                    close=float(row["Close"]),
                    volume=float(row["Volume"]),
                    timestamp=date,
                )
                for fill in fills:
                    trade = Trade(
                        timestamp=fill.timestamp,
                        symbol=fill.symbol,
                        side=fill.side,
                        quantity=fill.quantity,
                        price=fill.price,
                        commission=fill.commission,
                        asset_class=fill.asset_class,
                    )
                    self.portfolio.process_trade(trade)
                    all_trades.append(trade)
                    self.strategy.on_fill(fill.symbol, fill.quantity, fill.price)

            # Skip first lookback period for signal generation
            first_symbol = next(iter(window_data.values()))
            if len(first_symbol) < min(lookback, 20):
                self.portfolio.record_equity(date, current_prices)
                continue

            # Generate signals
            try:
                signals = self.strategy.generate_signals(window_data)
            except Exception:
                signals = []

            # Collect desired symbols and detect rebalancing mode
            desired_symbols: set[str] = set()
            is_rebalancing = False  # True if any signal uses target_weight

            for signal in signals:
                signal.timestamp = date

                # Risk check
                validated = self.risk_manager.validate_signal(
                    signal, self.portfolio, current_prices
                )
                if validated is None:
                    continue

                all_signals.append(validated)
                desired_symbols.add(validated.symbol)
                if validated.target_weight is not None:
                    is_rebalancing = True

                # Convert signal to order(s) — delta-aware for rebalancing
                orders = self._signal_to_orders(validated, current_prices)
                for order in orders:
                    self.broker.submit_order(order)

            # Auto-close positions no longer in the signal set
            # Only applies to rebalancing strategies (those using target_weight)
            if is_rebalancing and desired_symbols:
                for sym, pos in list(self.portfolio.get_all_positions().items()):
                    if sym not in desired_symbols:
                        side = Side.SELL if pos.is_long else Side.BUY
                        self.broker.submit_order(
                            Order(
                                symbol=sym,
                                side=side,
                                quantity=abs(pos.quantity),
                                order_type=OrderType.MARKET,
                                strategy_name=self.strategy.name,
                            )
                        )

            # Record equity
            self.portfolio.record_equity(date, current_prices)

        # Compute metrics
        equity_curve = self.portfolio.get_equity_curve()
        trade_returns = self._compute_trade_returns(all_trades)

        metrics = compute_metrics(
            equity_curve=equity_curve,
            trade_returns=trade_returns,
            benchmark=benchmark_curve,
        )

        return BacktestResult(
            equity_curve=equity_curve,
            trades=all_trades,
            metrics=metrics,
            signals=all_signals,
            portfolio=self.portfolio,
        )

    def _signal_to_orders(
        self, signal: Signal, current_prices: dict[str, float]
    ) -> list[Order]:
        """Convert a trading signal into broker orders (delta-aware)."""
        orders: list[Order] = []
        price = current_prices.get(signal.symbol, 0)

        if signal.signal_type in (SignalType.LONG, SignalType.SHORT):
            if price <= 0:
                return orders

            equity = self.portfolio.mark_to_market(current_prices)
            current_pos = self.portfolio.get_position(signal.symbol)
            current_qty = current_pos.quantity if current_pos else 0.0

            if signal.target_weight is not None or signal.target_quantity is not None:
                # --- Rebalancing mode: compute delta to target ---
                target_qty = signal.target_quantity
                if target_qty is None and signal.target_weight is not None:
                    # target_weight is signed: positive for long, negative for short
                    target_qty = signal.target_weight * equity / price

                if target_qty is None:
                    return orders

                delta = target_qty - current_qty

                # Skip if delta is too small (< 5% of target or trivial)
                if abs(target_qty) > 0:
                    relative_delta = abs(delta) / abs(target_qty)
                else:
                    relative_delta = 1.0
                if abs(delta) < 0.01 or (current_qty != 0 and relative_delta < 0.05):
                    return orders

                side = Side.BUY if delta > 0 else Side.SELL
                qty = round(abs(delta), 2)
            else:
                # --- Event-driven mode: fixed position size ---
                # Skip if already positioned in the same direction
                if signal.signal_type == SignalType.LONG and current_qty > 0:
                    return orders
                if signal.signal_type == SignalType.SHORT and current_qty < 0:
                    return orders

                # Close opposing position first, then open new
                default_weight = 1.0 / max(self.risk_limits.max_open_positions, 1)
                qty = round(abs(default_weight * equity / price), 2)

                if qty <= 0:
                    return orders

                side = Side.BUY if signal.signal_type == SignalType.LONG else Side.SELL

                # If we have an opposing position, close it first
                if current_qty != 0 and (
                    (signal.signal_type == SignalType.LONG and current_qty < 0)
                    or (signal.signal_type == SignalType.SHORT and current_qty > 0)
                ):
                    close_side = Side.BUY if current_qty < 0 else Side.SELL
                    orders.append(
                        Order(
                            symbol=signal.symbol,
                            side=close_side,
                            quantity=abs(current_qty),
                            order_type=OrderType.MARKET,
                            strategy_name=self.strategy.name,
                        )
                    )

            order = Order(
                symbol=signal.symbol,
                side=side,
                quantity=qty,
                order_type=OrderType.MARKET,
                limit_price=signal.price_target,
                strategy_name=self.strategy.name,
            )
            if signal.price_target is not None:
                order.order_type = OrderType.LIMIT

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

        # Multi-leg orders (options spreads, pairs, etc.)
        if signal.legs:
            for leg in signal.legs:
                leg_price = current_prices.get(leg.symbol, 0)
                if leg_price <= 0:
                    continue
                side = Side.BUY if leg.signal_type == SignalType.LONG else Side.SELL
                qty = abs(leg.ratio) * (signal.target_quantity or 1)
                orders.append(
                    Order(
                        symbol=leg.symbol,
                        side=side,
                        quantity=qty,
                        order_type=OrderType.MARKET,
                        strategy_name=self.strategy.name,
                    )
                )

        return orders

    def _compute_trade_returns(self, trades: list[Trade]) -> list[float]:
        """Compute per-round-trip trade returns."""
        # Track net position per symbol and compute returns on close
        net_positions: dict[
            str, float
        ] = {}  # symbol -> net qty (positive=long, negative=short)
        avg_prices: dict[str, float] = {}  # symbol -> average entry price
        round_trip_returns: list[float] = []

        for trade in trades:
            sym = trade.symbol
            current_qty = net_positions.get(sym, 0.0)
            trade_qty = trade.quantity if trade.side == Side.BUY else -trade.quantity

            if current_qty == 0:
                # Opening a new position
                net_positions[sym] = trade_qty
                avg_prices[sym] = trade.price
            elif (current_qty > 0 and trade_qty > 0) or (
                current_qty < 0 and trade_qty < 0
            ):
                # Adding to existing position
                total_cost = current_qty * avg_prices[sym] + trade_qty * trade.price
                net_positions[sym] = current_qty + trade_qty
                if net_positions[sym] != 0:
                    avg_prices[sym] = total_cost / net_positions[sym]
            else:
                # Reducing/closing position
                entry_price = avg_prices.get(sym, trade.price)
                if current_qty > 0:
                    # Was long, selling to close
                    ret = (trade.price - entry_price) / entry_price
                else:
                    # Was short, buying to close
                    ret = (entry_price - trade.price) / entry_price
                round_trip_returns.append(ret)

                new_qty = current_qty + trade_qty
                if abs(new_qty) < 1e-9:
                    net_positions[sym] = 0.0
                    avg_prices.pop(sym, None)
                else:
                    net_positions[sym] = new_qty
                    if (new_qty > 0) != (current_qty > 0):
                        avg_prices[sym] = trade.price  # reversed, new entry

        return round_trip_returns

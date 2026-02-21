# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
uv sync --extra dev          # Install all dependencies (including test deps)
uv run pytest                # Run all tests
uv run pytest tests/test_core/  # Run tests for a specific module
uv run pytest -x             # Stop on first failure
uv run python examples/backtest_momentum.py  # Run an example backtest
```

## Architecture

This is a Python library implementing 130+ algorithmic trading strategies from the "151 Trading Strategies" paper. It supports both backtesting and live trading through pluggable interfaces.

### Core Flow

```
DataProvider → Strategy.generate_signals() → RiskManager.validate_signal() → Broker.submit_order() → Fill → Portfolio
```

The backtester (`engine/backtest.py`) replays historical data bar-by-bar. The live trader (`engine/live.py`) polls real-time data. Both use the identical `Strategy` interface — strategies don't know which mode they're running in.

### Two Execution Modes

Strategies operate in one of two modes, determined by whether signals include `target_weight`:

- **Rebalancing mode** (`target_weight` set): The backtester computes delta quantities (target - current position) and auto-closes positions dropped from the signal set. Used by cross-sectional strategies (momentum ranking, sector rotation). A 5% minimum relative delta threshold prevents micro-rebalancing.
- **Event-driven mode** (no `target_weight`): Fixed position sizing via `1/max_open_positions` weight. Positions persist until an explicit EXIT signal. Used by discrete-signal strategies (MA crossover, pairs trading).

### Key Abstractions

- **Strategy** (`core/strategy.py`): ABC requiring `generate_signals(data: dict[str, DataFrame]) -> list[Signal]` and `required_data() -> DataRequirements`. Constructor pattern: `__init__(self, symbols: list[str], **params)`.
- **Signal** (`core/signal.py`): Pydantic model with `signal_type` (LONG/SHORT/EXIT/EXIT_LONG/EXIT_SHORT), `target_weight`, `target_quantity`, and optional `legs: list[SignalLeg]` for multi-leg trades.
- **DataProvider** (`data/base.py`): ABC with `get_bars()`, `get_multiple_bars()`, optional `get_option_chain()`. Reference impl: `YahooDataProvider`.
- **Broker** (`broker/base.py`): ABC with `submit_order()`, `on_bar()` → fills. `SimulatedBroker` handles market/limit/stop orders with slippage and commission.
- **RiskManager** (`core/risk.py`): Caps `target_weight` by `max_position_size` (sign-aware for shorts), halts trading at max drawdown, limits open positions.

### Strategy Organization

Strategies live in `strategies/<asset_class>/` (stocks, options, etfs, futures, fx, volatility, commodities, fixed_income, indexes, structured, convertibles, crypto, macro, misc). All extend `Strategy` and follow the same constructor/signal pattern.

Options strategies use `SignalLeg` for multi-leg positions. The `strategies/options/helpers.py` module provides strike selection, IV analysis, and signal construction utilities.

### Indicators

Shared quantitative functions in `indicators/`: moving averages (SMA/EMA/WMA/HP filter), volatility estimators (historical, GARCH, ATR, Bollinger), regression (OLS, PCA, Fama-French), statistics (cointegration, correlation, clustering), and options math (Black-Scholes, Greeks, IV).

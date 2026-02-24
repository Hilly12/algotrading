"""Backtest: Moving Average and Mean Reversion strategies on real data.

Uses Yahoo Finance to backtest two strategies side by side:
1. Two Moving Average crossover (Section 3.12) on individual stocks
2. ETF Mean Reversion using IBS (Section 4.4)
"""

from datetime import datetime

from algotrading import Backtester, RiskLimits, YahooDataProvider
from algotrading.strategies.etfs.mean_reversion import (
    ETFMeanReversion,
    ETFMeanReversionConfig,
)
from algotrading.strategies.stocks.moving_average import (
    TwoMAStrategy,
    TwoMAStrategyConfig,
)


def run_two_ma():
    """Run Two-MA crossover strategy on major stocks."""
    symbols = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA", "META", "JPM"]

    config = TwoMAStrategyConfig(
        symbols=symbols,
        fast_window=50,
        slow_window=200,
        ma_type="sma",
    )
    strategy = TwoMAStrategy(config)

    data_provider = YahooDataProvider()
    risk_limits = RiskLimits(max_position_size=0.15, max_drawdown=0.25)

    bt = Backtester(
        strategy=strategy,
        data_provider=data_provider,
        initial_cash=100_000,
        risk_limits=risk_limits,
    )

    print("=" * 50)
    print("TWO MOVING AVERAGE CROSSOVER (50/200 SMA)")
    print("=" * 50)
    print("Fetching real data from Yahoo Finance...\n")

    result = bt.run(
        start=datetime(2020, 1, 1),
        end=datetime(2024, 12, 31),
        benchmark_symbol="SPY",
    )

    print(result.summary())
    return result


def run_etf_mean_reversion():
    """Run ETF IBS mean-reversion strategy."""
    symbols = [
        "SPY",
        "QQQ",
        "IWM",
        "EFA",
        "EEM",
        "XLK",
        "XLF",
        "XLE",
        "XLV",
        "XLI",
        "GLD",
        "TLT",
        "HYG",
        "LQD",
    ]

    config = ETFMeanReversionConfig(
        symbols=symbols,
        long_pct=0.1,  # buy bottom 10% IBS (closed near low)
        short_pct=0.9,  # short top 10% IBS (closed near high)
    )
    strategy = ETFMeanReversion(config)

    data_provider = YahooDataProvider()
    risk_limits = RiskLimits(max_position_size=0.1, max_drawdown=0.15)

    bt = Backtester(
        strategy=strategy,
        data_provider=data_provider,
        initial_cash=100_000,
        risk_limits=risk_limits,
    )

    print("\n" + "=" * 50)
    print("ETF IBS MEAN REVERSION")
    print("=" * 50)
    print("Fetching real data from Yahoo Finance...\n")

    result = bt.run(
        start=datetime(2020, 1, 1),
        end=datetime(2024, 12, 31),
        benchmark_symbol="SPY",
    )

    print(result.summary())
    return result


def main():
    result_ma = run_two_ma()
    result_mr = run_etf_mean_reversion()

    print("\n" + "=" * 50)
    print("COMPARISON")
    print("=" * 50)
    print(f"{'Metric':<25} {'Two MA':<15} {'IBS MR':<15}")
    print("-" * 55)
    print(
        f"{'Total Return':<25} {result_ma.metrics.total_return:>13.2%} {result_mr.metrics.total_return:>13.2%}"
    )
    print(
        f"{'Sharpe Ratio':<25} {result_ma.metrics.sharpe_ratio:>13.2f} {result_mr.metrics.sharpe_ratio:>13.2f}"
    )
    print(
        f"{'Max Drawdown':<25} {result_ma.metrics.max_drawdown:>13.2%} {result_mr.metrics.max_drawdown:>13.2%}"
    )
    print(
        f"{'Win Rate':<25} {result_ma.metrics.win_rate:>13.2%} {result_mr.metrics.win_rate:>13.2%}"
    )
    print(
        f"{'Total Trades':<25} {result_ma.metrics.total_trades:>13d} {result_mr.metrics.total_trades:>13d}"
    )


if __name__ == "__main__":
    main()

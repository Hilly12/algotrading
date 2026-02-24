"""Backtest: Price Momentum Strategy on real S&P 500 stocks.

Uses Yahoo Finance data to backtest the cross-sectional price momentum
strategy (Section 3.1) on a universe of liquid US stocks.
"""

from datetime import datetime

from algotrading import Backtester, RiskLimits, YahooDataProvider
from algotrading.strategies.stocks.momentum import (
    PriceMomentumStrategy,
    PriceMomentumStrategyConfig,
)


def main():
    # Universe of liquid S&P 500 stocks
    symbols = [
        "AAPL",
        "MSFT",
        "GOOGL",
        "AMZN",
        "META",
        "NVDA",
        "TSLA",
        "JPM",
        "JNJ",
        "V",
        "PG",
        "UNH",
        "HD",
        "MA",
        "DIS",
        "PYPL",
        "BAC",
        "INTC",
        "CMCSA",
        "XOM",
        "T",
        "VZ",
        "PFE",
        "KO",
        "PEP",
        "CSCO",
        "ABBV",
        "NFLX",
        "CRM",
        "ORCL",
    ]

    # Initialize strategy: buy top 20%, short bottom 20%
    config = PriceMomentumStrategyConfig(
        symbols=symbols,
        formation_period=252,  # 12-month lookback
        skip_period=21,  # skip most recent month
        long_pct=0.8,
        short_pct=0.2,
    )
    strategy = PriceMomentumStrategy(config)

    # Data provider
    data_provider = YahooDataProvider()

    # Risk limits
    risk_limits = RiskLimits(
        max_position_size=0.1,  # 10% max per position
        max_drawdown=0.25,  # stop at 25% drawdown
        max_open_positions=30,
    )

    # Backtester
    bt = Backtester(
        strategy=strategy,
        data_provider=data_provider,
        initial_cash=100_000,
        risk_limits=risk_limits,
        commission_per_share=0.005,
        slippage_bps=5,
    )

    # Run backtest: 2020-2024
    print("Running momentum backtest (2020-2024)...")
    print("Fetching real market data from Yahoo Finance...\n")

    result = bt.run(
        start=datetime(2020, 1, 1),
        end=datetime(2024, 12, 31),
        benchmark_symbol="SPY",
    )

    # Print results
    print(result.summary())
    print(f"Total trades: {len(result.trades)}")
    print(f"Total signals: {len(result.signals)}")

    # Plot
    try:
        # Fetch benchmark for comparison plot
        bench = data_provider.get_bars(
            "SPY", start=datetime(2020, 1, 1), end=datetime(2024, 12, 31)
        )
        result.plot(benchmark=bench["Close"] if not bench.empty else None)
    except Exception as e:
        print(f"(Plot skipped: {e})")


if __name__ == "__main__":
    main()

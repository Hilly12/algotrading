"""Backtest: Pairs Trading Strategy on real data.

Uses Yahoo Finance to find cointegrated pairs among tech stocks
and trade the spread using z-score mean reversion (Section 3.8).
"""

from datetime import datetime

from algotrading import Backtester, YahooDataProvider, RiskLimits
from algotrading.strategies.stocks.pairs import PairsTradingStrategy


def main():
    # Universe: tech stocks likely to have cointegrated pairs
    symbols = [
        "GOOGL", "META", "MSFT", "AAPL", "CRM", "ORCL", "NOW", "ADBE",
        "INTC", "AMD", "NVDA", "AVGO", "QCOM", "TXN",
        "JPM", "BAC", "GS", "MS", "C", "WFC",
    ]

    strategy = PairsTradingStrategy(
        symbols=symbols,
        entry_zscore=2.0,
        exit_zscore=0.5,
        stop_zscore=4.0,
        lookback=60,
        recalibration_interval=63,
        max_pairs=5,
    )

    data_provider = YahooDataProvider()

    risk_limits = RiskLimits(
        max_position_size=0.15,
        max_drawdown=0.20,
        max_open_positions=20,
    )

    bt = Backtester(
        strategy=strategy,
        data_provider=data_provider,
        initial_cash=100_000,
        risk_limits=risk_limits,
        commission_per_share=0.005,
        slippage_bps=5,
    )

    print("Running pairs trading backtest (2021-2024)...")
    print("Fetching real market data from Yahoo Finance...\n")

    result = bt.run(
        start=datetime(2021, 1, 1),
        end=datetime(2024, 12, 31),
        benchmark_symbol="SPY",
    )

    print(result.summary())
    print(f"Total trades: {len(result.trades)}")

    try:
        bench = data_provider.get_bars("SPY", start=datetime(2021, 1, 1), end=datetime(2024, 12, 31))
        result.plot(benchmark=bench["Close"] if not bench.empty else None)
    except Exception as e:
        print(f"(Plot skipped: {e})")


if __name__ == "__main__":
    main()

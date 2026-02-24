"""Backtest: Dual-Momentum ETF Sector Rotation on real data.

Uses Yahoo Finance to backtest the dual-momentum sector rotation
strategy (Section 4.1.2) on US sector ETFs with absolute momentum
filter and safe-haven rotation.
"""

from datetime import datetime

from algotrading import Backtester, RiskLimits, YahooDataProvider
from algotrading.strategies.etfs.rotation import (
    DualMomentumRotation,
    DualMomentumRotationConfig,
)


def main():
    # US sector ETFs
    symbols = [
        "XLK",  # Technology
        "XLF",  # Financials
        "XLV",  # Healthcare
        "XLE",  # Energy
        "XLI",  # Industrials
        "XLY",  # Consumer Discretionary
        "XLP",  # Consumer Staples
        "XLU",  # Utilities
        "XLB",  # Materials
        "XLRE",  # Real Estate
        "XLC",  # Communication Services
    ]

    config = DualMomentumRotationConfig(
        symbols=symbols,
        formation_period=126,  # 6-month momentum lookback
        market_symbol="SPY",  # broad market filter
        safe_haven_symbol="AGG",  # rotate to bonds when market is down
        abs_lookback=200,  # 200-day MA for absolute momentum
        long_pct=0.7,  # buy top 30%
    )
    strategy = DualMomentumRotation(config)

    data_provider = YahooDataProvider()

    risk_limits = RiskLimits(
        max_position_size=0.25,
        max_drawdown=0.20,
        max_open_positions=15,
    )

    bt = Backtester(
        strategy=strategy,
        data_provider=data_provider,
        initial_cash=100_000,
        risk_limits=risk_limits,
        commission_per_share=0.001,
        slippage_bps=3,
    )

    print("Running dual-momentum ETF rotation backtest (2019-2024)...")
    print("Fetching real market data from Yahoo Finance...\n")

    result = bt.run(
        start=datetime(2019, 1, 1),
        end=datetime(2024, 12, 31),
        benchmark_symbol="SPY",
    )

    print(result.summary())
    print(f"Total trades: {len(result.trades)}")

    try:
        bench = data_provider.get_bars(
            "SPY", start=datetime(2019, 1, 1), end=datetime(2024, 12, 31)
        )
        result.plot(benchmark=bench["Close"] if not bench.empty else None)
    except Exception as e:
        print(f"(Plot skipped: {e})")


if __name__ == "__main__":
    main()

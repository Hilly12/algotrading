"""Performance metrics for backtesting and live trading."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PerformanceMetrics:
    """Computed performance metrics for a strategy run."""

    total_return: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    max_drawdown_duration_days: int
    win_rate: float
    profit_factor: float
    total_trades: int
    avg_trade_return: float
    best_trade: float
    worst_trade: float
    exposure_pct: float  # % of time in the market
    alpha: float
    beta: float

    def summary(self) -> str:
        return (
            f"Performance Summary\n"
            f"{'=' * 40}\n"
            f"Total Return:       {self.total_return:>10.2%}\n"
            f"Annual Return:      {self.annualized_return:>10.2%}\n"
            f"Annual Volatility:  {self.annualized_volatility:>10.2%}\n"
            f"Sharpe Ratio:       {self.sharpe_ratio:>10.2f}\n"
            f"Sortino Ratio:      {self.sortino_ratio:>10.2f}\n"
            f"Calmar Ratio:       {self.calmar_ratio:>10.2f}\n"
            f"Max Drawdown:       {self.max_drawdown:>10.2%}\n"
            f"Max DD Duration:    {self.max_drawdown_duration_days:>10d} days\n"
            f"Win Rate:           {self.win_rate:>10.2%}\n"
            f"Profit Factor:      {self.profit_factor:>10.2f}\n"
            f"Total Trades:       {self.total_trades:>10d}\n"
            f"Avg Trade Return:   {self.avg_trade_return:>10.2%}\n"
            f"Best Trade:         {self.best_trade:>10.2%}\n"
            f"Worst Trade:        {self.worst_trade:>10.2%}\n"
            f"Exposure:           {self.exposure_pct:>10.2%}\n"
            f"Alpha:              {self.alpha:>10.4f}\n"
            f"Beta:               {self.beta:>10.4f}\n"
        )


def compute_metrics(
    equity_curve: pd.Series,
    trade_returns: list[float] | None = None,
    benchmark: pd.Series | None = None,
    risk_free_rate: float = 0.04,
    trading_days: int = 252,
) -> PerformanceMetrics:
    """Compute all performance metrics from an equity curve.

    Args:
        equity_curve: Series of portfolio values indexed by date.
        trade_returns: List of per-trade percentage returns.
        benchmark: Optional benchmark equity curve for alpha/beta.
        risk_free_rate: Annual risk-free rate.
        trading_days: Trading days per year.
    """
    if len(equity_curve) < 2:
        return _empty_metrics()

    # Daily returns
    daily_returns = equity_curve.pct_change().dropna()
    if daily_returns.empty:
        return _empty_metrics()

    # Total return
    total_return = (equity_curve.iloc[-1] / equity_curve.iloc[0]) - 1

    # Annualized return
    n_days = (equity_curve.index[-1] - equity_curve.index[0]).days
    if n_days <= 0:
        n_days = len(equity_curve)
    years = n_days / 365.25
    annualized_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0.0

    # Volatility
    daily_vol = daily_returns.std()
    annualized_vol = daily_vol * np.sqrt(trading_days)

    # Sharpe ratio
    daily_rf = (1 + risk_free_rate) ** (1 / trading_days) - 1
    excess_returns = daily_returns - daily_rf
    sharpe = (
        (excess_returns.mean() / daily_returns.std() * np.sqrt(trading_days))
        if daily_returns.std() > 0
        else 0.0
    )

    # Sortino ratio
    downside_returns = daily_returns[daily_returns < daily_rf]
    downside_vol = downside_returns.std() if len(downside_returns) > 0 else 0.0
    sortino = (
        (excess_returns.mean() / downside_vol * np.sqrt(trading_days))
        if downside_vol > 0
        else 0.0
    )

    # Drawdown
    cumulative = (1 + daily_returns).cumprod()
    running_max = cumulative.cummax()
    drawdowns = (cumulative - running_max) / running_max
    max_drawdown = abs(drawdowns.min()) if len(drawdowns) > 0 else 0.0

    # Max drawdown duration
    is_dd = drawdowns < 0
    dd_groups = (~is_dd).cumsum()
    if is_dd.any():
        dd_durations = is_dd.groupby(dd_groups).sum()
        max_dd_duration = int(dd_durations.max())
    else:
        max_dd_duration = 0

    # Calmar ratio
    calmar = annualized_return / max_drawdown if max_drawdown > 0 else 0.0

    # Trade statistics
    if trade_returns and len(trade_returns) > 0:
        wins = [r for r in trade_returns if r > 0]
        losses = [r for r in trade_returns if r <= 0]
        win_rate = len(wins) / len(trade_returns)
        gross_profit = sum(wins) if wins else 0.0
        gross_loss = abs(sum(losses)) if losses else 0.0
        profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")
        avg_trade_return = np.mean(trade_returns)
        best_trade = max(trade_returns)
        worst_trade = min(trade_returns)
        total_trades = len(trade_returns)
    else:
        win_rate = 0.0
        profit_factor = 0.0
        avg_trade_return = 0.0
        best_trade = 0.0
        worst_trade = 0.0
        total_trades = 0

    # Exposure (% of time with nonzero returns suggesting a position)
    nonzero_days = (daily_returns != 0).sum()
    exposure_pct = nonzero_days / len(daily_returns) if len(daily_returns) > 0 else 0.0

    # Alpha and Beta vs benchmark
    alpha, beta = 0.0, 0.0
    if benchmark is not None and len(benchmark) > 1:
        bench_returns = benchmark.pct_change().dropna()
        # Align
        common_idx = daily_returns.index.intersection(bench_returns.index)
        if len(common_idx) > 1:
            strat = daily_returns.loc[common_idx]
            bench = bench_returns.loc[common_idx]
            cov_matrix = np.cov(strat, bench)
            beta = cov_matrix[0, 1] / cov_matrix[1, 1] if cov_matrix[1, 1] > 0 else 0.0
            alpha = annualized_return - (
                risk_free_rate + beta * (bench.mean() * trading_days - risk_free_rate)
            )

    return PerformanceMetrics(
        total_return=total_return,
        annualized_return=annualized_return,
        annualized_volatility=annualized_vol,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        calmar_ratio=calmar,
        max_drawdown=max_drawdown,
        max_drawdown_duration_days=max_dd_duration,
        win_rate=win_rate,
        profit_factor=profit_factor,
        total_trades=total_trades,
        avg_trade_return=float(avg_trade_return),
        best_trade=best_trade,
        worst_trade=worst_trade,
        exposure_pct=exposure_pct,
        alpha=alpha,
        beta=beta,
    )


def _empty_metrics() -> PerformanceMetrics:
    return PerformanceMetrics(
        total_return=0.0,
        annualized_return=0.0,
        annualized_volatility=0.0,
        sharpe_ratio=0.0,
        sortino_ratio=0.0,
        calmar_ratio=0.0,
        max_drawdown=0.0,
        max_drawdown_duration_days=0,
        win_rate=0.0,
        profit_factor=0.0,
        total_trades=0,
        avg_trade_return=0.0,
        best_trade=0.0,
        worst_trade=0.0,
        exposure_pct=0.0,
        alpha=0.0,
        beta=0.0,
    )

"""Risk management module."""

from __future__ import annotations

from dataclasses import dataclass

from .portfolio import Portfolio
from .signal import Signal, SignalType


@dataclass
class RiskLimits:
    """Risk limits for portfolio-level risk management."""

    max_position_size: float = 0.1  # max % of portfolio per position
    max_portfolio_leverage: float = 1.0  # max gross exposure / equity
    max_drawdown: float = 0.2  # max drawdown before halting
    max_correlation: float = 0.8  # max correlation between positions
    max_sector_exposure: float = 0.3  # max % in one sector
    max_open_positions: int = 50
    commission_per_share: float = 0.001
    commission_per_contract: float = 0.65  # options
    slippage_bps: float = 5.0  # basis points of slippage


class RiskManager:
    """Validates signals against risk limits before execution."""

    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()
        self._halted = False
        self._peak_equity = 0.0

    def validate_signal(
        self, signal: Signal, portfolio: Portfolio, current_prices: dict[str, float]
    ) -> Signal | None:
        """Validate and potentially modify a signal based on risk limits.

        Returns None if the signal should be rejected.
        """
        if self._halted:
            return None

        equity = portfolio.mark_to_market(current_prices)
        self._peak_equity = max(self._peak_equity, equity)

        # Check drawdown
        if self._peak_equity > 0:
            drawdown = (self._peak_equity - equity) / self._peak_equity
            if drawdown >= self.limits.max_drawdown:
                self._halted = True
                return None

        # Check max open positions (allow exits)
        if signal.signal_type in (SignalType.LONG, SignalType.SHORT):
            if len(portfolio.get_all_positions()) >= self.limits.max_open_positions:
                if signal.symbol not in portfolio.get_all_positions():
                    return None

        # Cap target_weight by max_position_size (handles both long and short)
        if signal.target_weight is not None:
            cap = self.limits.max_position_size
            if abs(signal.target_weight) > cap:
                sign = 1.0 if signal.target_weight > 0 else -1.0
                signal.target_weight = sign * cap

        return signal

    def calculate_commission(
        self, quantity: float, price: float, is_option: bool = False
    ) -> float:
        if is_option:
            return abs(quantity) * self.limits.commission_per_contract
        return abs(quantity) * self.limits.commission_per_share

    def apply_slippage(self, price: float, side: str) -> float:
        slippage = price * self.limits.slippage_bps / 10_000
        if side == "buy":
            return price + slippage
        return price - slippage

    def reset(self) -> None:
        self._halted = False
        self._peak_equity = 0.0

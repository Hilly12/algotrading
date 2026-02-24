"""Market-making strategy from '151 Trading Strategies'.

Implements:
- MarketMakingStrategy (Section 3.19): Post limit orders on both sides of the
  book around the mid-price to earn the bid-ask spread.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe
from algotrading.indicators.volatility import atr


class MarketMakingStrategyConfig(Config):
    symbols: list[str]
    base_spread_pct: float = 0.001
    vol_multiplier: float = 2.0
    max_inventory: int = 1000
    inventory_skew: float = 0.5
    atr_window: int = 14
    order_size: float = 0.1


class MarketMakingStrategy(Strategy[MarketMakingStrategyConfig]):
    """Market-making strategy (Section 3.19).

    The market maker earns the bid-ask spread by continuously posting limit
    orders on both sides of the market.  The strategy adapts its quoting
    width (spread around mid) based on recent volatility and inventory risk.

    When running in a backtest context (no live order book), the strategy
    estimates the effective bid/ask from OHLCV data and produces signals that
    represent desired limit-order placements.

    For live trading, the strategy expects order-book data via kwargs:
        kwargs["order_books"] : dict[str, OrderBook]

    Parameters
    ----------
    symbols : list[str]
    base_spread_pct : float
        Minimum half-spread around mid-price (default 0.001 = 10bps).
    vol_multiplier : float
        Spread widens by this * recent_vol (default 2.0).
    max_inventory : int
        Maximum net position (shares) per symbol before skewing quotes
        (default 1000).
    inventory_skew : float
        How aggressively to skew quotes to reduce inventory (default 0.5).
    atr_window : int
        ATR lookback for volatility-adjusted spread (default 14).
    order_size : float
        Size of each limit order as a fraction of max_inventory (default 0.1).
    """

    name: str = "Market Making (3.19)"
    asset_classes: list[AssetClass] = [AssetClass.STOCK]

    def __init__(self, config: MarketMakingStrategyConfig) -> None:
        super().__init__(config)
        self._inventory: dict[str, float] = {s: 0.0 for s in config.symbols}

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _compute_half_spread(
        self,
        mid: float,
        recent_atr: float,
    ) -> float:
        """Compute the half-spread (distance from mid to bid/ask)."""
        base = mid * self.config.base_spread_pct
        vol_component = self.config.vol_multiplier * recent_atr
        return max(base, vol_component)

    def _inventory_skew_offset(self, symbol: str, half_spread: float) -> float:
        """Compute a price offset to skew quotes toward reducing inventory.

        Positive offset means we want to *sell* (move ask closer to mid),
        negative means we want to *buy* (move bid closer to mid).
        """
        inv = self._inventory.get(symbol, 0.0)
        if self.config.max_inventory == 0:
            return 0.0
        ratio = inv / self.config.max_inventory  # -1 to 1
        return ratio * self.config.inventory_skew * half_spread

    # ------------------------------------------------------------------
    # Signals
    # ------------------------------------------------------------------

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        order_books = kwargs.get("order_books", {})

        for symbol in self.config.symbols:
            df = data.get(symbol)
            if df is None or len(df) < self.config.atr_window + 5:
                continue

            close = df["Close"]
            high = df["High"]
            low = df["Low"]

            # Mid price
            ob = order_books.get(symbol)
            if ob is not None and ob.mid_price is not None:
                mid = ob.mid_price
            else:
                mid = float(close.iloc[-1])

            # ATR-based spread
            atr_val = atr(high, low, close, self.config.atr_window)
            recent_atr = (
                float(atr_val.iloc[-1]) if not atr_val.dropna().empty else mid * 0.01
            )

            half_spread = self._compute_half_spread(mid, recent_atr)
            skew = self._inventory_skew_offset(symbol, half_spread)

            bid_price = mid - half_spread + skew
            ask_price = mid + half_spread + skew

            order_qty = self.config.order_size * self.config.max_inventory

            inv = self._inventory.get(symbol, 0.0)

            # Always post both sides (unless inventory limit reached)
            # Buy side
            if inv < self.config.max_inventory:
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.LONG,
                        strength=0.5,
                        price_target=round(bid_price, 4),
                        target_quantity=order_qty,
                        metadata={
                            "side": "bid",
                            "mid": mid,
                            "half_spread": half_spread,
                            "skew": skew,
                            "inventory": inv,
                        },
                    )
                )

            # Sell side
            if inv > -self.config.max_inventory:
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=symbol,
                        signal_type=SignalType.SHORT,
                        strength=0.5,
                        price_target=round(ask_price, 4),
                        target_quantity=order_qty,
                        metadata={
                            "side": "ask",
                            "mid": mid,
                            "half_spread": half_spread,
                            "skew": skew,
                            "inventory": inv,
                        },
                    )
                )

        return signals

    def on_fill(self, symbol: str, quantity: float, price: float) -> None:
        """Update internal inventory tracking on fill."""
        self._inventory[symbol] = self._inventory.get(symbol, 0.0) + quantity

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.MINUTE_1,
            lookback_days=5,
            need_order_book=True,
        )

"""FX Triangular Arbitrage strategy (Section 8.5).

Detects when the cross-rate implied by two currency pairs differs from the
direct quote.  For example, if EUR/USD * USD/JPY != EUR/JPY, exploit the
discrepancy by trading the three legs simultaneously.

This strategy requires tick-level or very high-frequency data and works best
on intraday timeframes.  In practice, execution speed and transaction costs
dominate, so the strategy includes configurable thresholds for minimum
arbitrage profit after costs.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class TriangularArbitrageStrategyConfig(Config):
    symbols: list[str]
    triangles: Any = None
    min_profit_bps: float = 5.0
    transaction_cost_bps: float = 1.0


class TriangularArbitrageStrategy(Strategy[TriangularArbitrageStrategyConfig]):
    """FX Triangular Arbitrage (Section 8.5).

    Given three currency pairs forming a triangle (e.g., EUR/USD, USD/JPY,
    EUR/JPY), the no-arbitrage condition requires:

        EUR/USD * USD/JPY = EUR/JPY

    When this condition is violated beyond transaction costs, execute:
    - If implied_cross > direct_cross: Buy direct, sell the two legs.
    - If implied_cross < direct_cross: Sell direct, buy the two legs.

    Each triangle is specified as a tuple of (pair_AB, pair_BC, pair_AC)
    passed in kwargs["triangles"], or auto-detected from the symbol list.

    Parameters
    ----------
    symbols : list[str]
        FX pair symbols used to form triangles.
    triangles : list[tuple[str, str, str]] | None
        Explicit triangle definitions: (pair_AB, pair_BC, pair_AC).
        If None, the strategy attempts to auto-detect from symbols.
    min_profit_bps : float
        Minimum implied profit in basis points after costs to trigger (default 5.0).
    transaction_cost_bps : float
        Estimated round-trip transaction cost per leg in bps (default 1.0).
    """

    name: str = "FX Triangular Arbitrage (8.5)"
    asset_classes: list[AssetClass] = [AssetClass.FOREX]

    @staticmethod
    def _parse_pair(pair: str) -> tuple[str, str]:
        """Parse a currency pair string into (base, quote) currencies.

        Handles formats: EURUSD, EUR/USD, EUR_USD.
        """
        pair = pair.replace("/", "").replace("_", "").upper()
        if len(pair) == 6:
            return pair[:3], pair[3:]
        return pair, ""

    @staticmethod
    def _detect_triangles(symbols: list[str]) -> list[tuple[str, str, str]]:
        """Auto-detect triangles from a list of currency pairs."""
        pair_map: dict[tuple[str, str], str] = {}
        currencies: set[str] = set()

        for sym in symbols:
            base, quote = TriangularArbitrageStrategy._parse_pair(sym)
            if base and quote:
                pair_map[(base, quote)] = sym
                currencies.add(base)
                currencies.add(quote)

        triangles: list[tuple[str, str, str]] = []
        currency_list = sorted(currencies)
        n = len(currency_list)

        for i in range(n):
            for j in range(i + 1, n):
                for k in range(j + 1, n):
                    a, b, c = currency_list[i], currency_list[j], currency_list[k]
                    # Check if all three pairs exist (in either direction)
                    ab = pair_map.get((a, b)) or pair_map.get((b, a))
                    bc = pair_map.get((b, c)) or pair_map.get((c, b))
                    ac = pair_map.get((a, c)) or pair_map.get((c, a))
                    if ab and bc and ac:
                        triangles.append((ab, bc, ac))

        return triangles

    def _get_rate(
        self, data: dict[str, pd.DataFrame], pair: str, base: str, quote: str
    ) -> float | None:
        """Get the latest exchange rate, inverting if necessary."""
        df = data.get(pair)
        if df is None or len(df) == 0:
            return None

        rate = float(df["Close"].iloc[-1])
        pair_base, pair_quote = self._parse_pair(pair)

        # If the pair is inverted relative to what we need, take reciprocal
        if pair_base == quote and pair_quote == base:
            return 1.0 / rate if rate != 0 else None
        return rate

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        triangles = self.config.triangles
        if triangles is None:
            triangles = self._detect_triangles(self.config.symbols)

        total_cost_bps = 3.0 * self.config.transaction_cost_bps  # 3 legs
        threshold_bps = self.config.min_profit_bps + total_cost_bps

        for pair_ab, pair_bc, pair_ac in triangles:
            # Get latest rates
            df_ab = data.get(pair_ab)
            df_bc = data.get(pair_bc)
            df_ac = data.get(pair_ac)

            if df_ab is None or df_bc is None or df_ac is None:
                continue
            if len(df_ab) == 0 or len(df_bc) == 0 or len(df_ac) == 0:
                continue

            rate_ab = float(df_ab["Close"].iloc[-1])
            rate_bc = float(df_bc["Close"].iloc[-1])
            rate_ac = float(df_ac["Close"].iloc[-1])

            if rate_ab <= 0 or rate_bc <= 0 or rate_ac <= 0:
                continue

            # Implied cross rate: AB * BC should equal AC
            implied_ac = rate_ab * rate_bc
            discrepancy_bps = (implied_ac / rate_ac - 1.0) * 10000.0

            if abs(discrepancy_bps) < threshold_bps:
                continue

            profit_bps = abs(discrepancy_bps) - total_cost_bps
            strength = float(min(profit_bps / 20.0, 1.0))

            if discrepancy_bps > 0:
                # Implied > Direct: buy AC directly, sell AB and BC
                legs = [
                    SignalLeg(
                        symbol=pair_ac,
                        signal_type=SignalType.LONG,
                        ratio=1.0,
                        metadata={"role": "direct_cross"},
                    ),
                    SignalLeg(
                        symbol=pair_ab,
                        signal_type=SignalType.SHORT,
                        ratio=1.0,
                        metadata={"role": "leg_1"},
                    ),
                    SignalLeg(
                        symbol=pair_bc,
                        signal_type=SignalType.SHORT,
                        ratio=1.0,
                        metadata={"role": "leg_2"},
                    ),
                ]
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=pair_ac,
                        signal_type=SignalType.LONG,
                        strength=strength,
                        legs=legs,
                        metadata={
                            "strategy": "triangular_arb",
                            "implied_rate": float(implied_ac),
                            "direct_rate": float(rate_ac),
                            "discrepancy_bps": float(discrepancy_bps),
                            "profit_bps": float(profit_bps),
                            "triangle": [pair_ab, pair_bc, pair_ac],
                        },
                    )
                )
            else:
                # Implied < Direct: sell AC directly, buy AB and BC
                legs = [
                    SignalLeg(
                        symbol=pair_ac,
                        signal_type=SignalType.SHORT,
                        ratio=1.0,
                        metadata={"role": "direct_cross"},
                    ),
                    SignalLeg(
                        symbol=pair_ab,
                        signal_type=SignalType.LONG,
                        ratio=1.0,
                        metadata={"role": "leg_1"},
                    ),
                    SignalLeg(
                        symbol=pair_bc,
                        signal_type=SignalType.LONG,
                        ratio=1.0,
                        metadata={"role": "leg_2"},
                    ),
                ]
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=pair_ac,
                        signal_type=SignalType.SHORT,
                        strength=strength,
                        legs=legs,
                        metadata={
                            "strategy": "triangular_arb",
                            "implied_rate": float(implied_ac),
                            "direct_rate": float(rate_ac),
                            "discrepancy_bps": float(discrepancy_bps),
                            "profit_bps": float(profit_bps),
                            "triangle": [pair_ab, pair_bc, pair_ac],
                        },
                    )
                )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=self.config.symbols,
            timeframe=Timeframe.MINUTE_1,
            lookback_days=1,
        )

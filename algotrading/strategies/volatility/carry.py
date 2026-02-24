"""Volatility Carry with ETNs strategy (Sections 7.3, 7.3.1).

Short VXX (short-term VIX futures ETN) to capture the roll yield from
contango in the VIX futures term structure.  Optionally hedge with VIX
futures to reduce exposure to VIX spikes.

VXX systematically loses value because it must roll front-month VIX futures
into the next month, paying the contango premium each cycle.  This strategy
harvests that structural decay.
"""

from datetime import datetime
from typing import Any

import pandas as pd

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class VolatilityCarryStrategyConfig(Config):
    symbols: list[str]
    vxx_symbol: str = "VXX"
    vix_symbol: str = "VIX"
    ux1_symbol: str = "UX1"
    ux2_symbol: str = "UX2"
    vix_panic_threshold: float = 30.0
    min_contango_pct: float = 0.02


class VolatilityCarryStrategy(Strategy[VolatilityCarryStrategyConfig]):
    """Volatility Carry via Short VXX (Section 7.3).

    Core trade: Short VXX to capture the negative roll yield inherent in
    short-term VIX futures ETNs.

    Entry conditions:
    - VIX futures term structure is in contango (front-month < second-month).
    - Optional: VIX is below a certain level (low-vol environment).

    Exit conditions:
    - Term structure flips to backwardation.
    - VIX spikes above a panic threshold.

    Parameters
    ----------
    symbols : list[str]
        Should include VXX and optionally VIX, UX1, UX2.
    vxx_symbol : str
        Symbol for the short-term VIX ETN (default "VXX").
    vix_symbol : str
        Symbol for VIX spot (default "VIX").
    ux1_symbol : str
        Front-month VIX futures (default "UX1").
    ux2_symbol : str
        Second-month VIX futures (default "UX2").
    vix_panic_threshold : float
        VIX level above which to exit/avoid the trade (default 30.0).
    min_contango_pct : float
        Minimum contango (UX2/UX1 - 1) to enter (default 0.02 = 2%).
    """

    name: str = "Volatility Carry Short VXX (7.3)"
    asset_classes: list[AssetClass] = [AssetClass.VOLATILITY, AssetClass.ETF]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        vxx_df = data.get(self.config.vxx_symbol)
        vix_df = data.get(self.config.vix_symbol)
        ux1_df = data.get(self.config.ux1_symbol)
        ux2_df = data.get(self.config.ux2_symbol)

        if vxx_df is None or len(vxx_df) == 0:
            return signals

        # Check VIX panic level
        if vix_df is not None and len(vix_df) > 0:
            vix_level = float(vix_df["Close"].iloc[-1])
            if vix_level > self.config.vix_panic_threshold:
                # Exit signal if VIX is too high
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=self.config.vxx_symbol,
                        signal_type=SignalType.EXIT,
                        strength=1.0,
                        metadata={"reason": "vix_panic", "vix_level": vix_level},
                    )
                )
                return signals
        else:
            vix_level = None

        # Check contango condition
        contango_pct = None
        if ux1_df is not None and ux2_df is not None:
            if len(ux1_df) > 0 and len(ux2_df) > 0:
                ux1_price = float(ux1_df["Close"].iloc[-1])
                ux2_price = float(ux2_df["Close"].iloc[-1])
                if ux1_price > 0:
                    contango_pct = (ux2_price / ux1_price) - 1.0

        if contango_pct is not None and contango_pct < self.config.min_contango_pct:
            # Not enough contango -- exit or skip
            if contango_pct < 0:
                # Backwardation: exit
                signals.append(
                    Signal(
                        timestamp=now,
                        symbol=self.config.vxx_symbol,
                        signal_type=SignalType.EXIT,
                        strength=0.8,
                        metadata={
                            "reason": "backwardation",
                            "contango_pct": contango_pct,
                        },
                    )
                )
            return signals

        # Contango confirmed (or no futures data to check): short VXX
        strength = 0.6
        if contango_pct is not None:
            strength = float(min(contango_pct / 0.10, 1.0))

        signals.append(
            Signal(
                timestamp=now,
                symbol=self.config.vxx_symbol,
                signal_type=SignalType.SHORT,
                strength=strength,
                metadata={
                    "contango_pct": float(contango_pct)
                    if contango_pct is not None
                    else None,
                    "vix_level": float(vix_level) if vix_level is not None else None,
                },
            )
        )

        return signals

    def required_data(self) -> DataRequirements:
        symbols = [self.config.vxx_symbol]
        for s in [
            self.config.vix_symbol,
            self.config.ux1_symbol,
            self.config.ux2_symbol,
        ]:
            if s not in symbols:
                symbols.append(s)
        return DataRequirements(
            symbols=symbols,
            timeframe=Timeframe.DAILY,
            lookback_days=60,
        )


class HedgedVolatilityCarryStrategyConfig(Config):
    symbols: list[str]
    vxx_symbol: str = "VXX"
    futures_symbol: str = "UX1"
    hedge_ratio_window: int = 60
    hedge_ratio_cap: float = 0.5


class HedgedVolatilityCarryStrategy(Strategy[HedgedVolatilityCarryStrategyConfig]):
    """Hedged Volatility Carry (Section 7.3.1).

    Short VXX and hedge with a long position in VIX futures sized to provide
    tail-risk protection.  The hedge ratio is determined by the beta of VXX
    returns to VIX futures returns over a rolling window.

    Parameters
    ----------
    symbols : list[str]
        Should include VXX and VIX futures.
    vxx_symbol : str
        Short-term VIX ETN (default "VXX").
    futures_symbol : str
        VIX futures for hedging (default "UX1").
    hedge_ratio_window : int
        Rolling window for computing hedge beta (default 60).
    hedge_ratio_cap : float
        Maximum hedge ratio (default 0.5, i.e. hedge up to 50% of VXX notional).
    """

    name: str = "Hedged Volatility Carry (7.3.1)"
    asset_classes: list[AssetClass] = [
        AssetClass.VOLATILITY,
        AssetClass.ETF,
        AssetClass.FUTURE,
    ]

    def _compute_hedge_ratio(self, vxx_rets: pd.Series, fut_rets: pd.Series) -> float:
        """Compute the beta of VXX returns to VIX futures returns."""
        aligned = pd.DataFrame({"vxx": vxx_rets, "fut": fut_rets}).dropna()
        if len(aligned) < 20:
            return 0.3  # default hedge ratio

        cov = aligned["vxx"].cov(aligned["fut"])
        var_fut = aligned["fut"].var()
        if var_fut <= 0:
            return 0.3

        beta = cov / var_fut
        return float(min(abs(beta), self.config.hedge_ratio_cap))

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        vxx_df = data.get(self.config.vxx_symbol)
        fut_df = data.get(self.config.futures_symbol)

        if vxx_df is None or fut_df is None:
            return signals
        if (
            len(vxx_df) < self.config.hedge_ratio_window
            or len(fut_df) < self.config.hedge_ratio_window
        ):
            return signals

        vxx_rets = vxx_df["Close"].pct_change().iloc[-self.config.hedge_ratio_window :]
        fut_rets = fut_df["Close"].pct_change().iloc[-self.config.hedge_ratio_window :]

        hedge_ratio = self._compute_hedge_ratio(vxx_rets, fut_rets)

        legs = [
            SignalLeg(
                symbol=self.config.vxx_symbol,
                signal_type=SignalType.SHORT,
                ratio=1.0,
                metadata={"role": "carry_leg"},
            ),
            SignalLeg(
                symbol=self.config.futures_symbol,
                signal_type=SignalType.LONG,
                ratio=hedge_ratio,
                metadata={"role": "hedge_leg"},
            ),
        ]

        signals.append(
            Signal(
                timestamp=now,
                symbol=self.config.vxx_symbol,
                signal_type=SignalType.SHORT,
                strength=0.7,
                legs=legs,
                metadata={
                    "hedge_ratio": hedge_ratio,
                    "strategy": "hedged_vol_carry",
                },
            )
        )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.vxx_symbol, self.config.futures_symbol],
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.hedge_ratio_window + 10,
        )

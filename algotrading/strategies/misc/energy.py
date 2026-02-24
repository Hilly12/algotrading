"""Spark Spread strategy (Section 14.4).

Trade the spread between electricity prices and natural gas prices,
representing the gross margin of a gas-fired power plant.  The spark spread
is defined as:

    Spark Spread = Electricity Price - (Heat Rate * Gas Price)

where Heat Rate is the efficiency of converting gas to electricity (typically
7,000-10,000 BTU/kWh).

When the spark spread is historically wide, sell (short electricity, long gas);
when narrow or negative, buy (long electricity, short gas).
"""

from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from pydantic import computed_field

from algotrading.core.base_config import Config
from algotrading.core.signal import Signal, SignalLeg, SignalType
from algotrading.core.strategy import DataRequirements, Strategy
from algotrading.core.types import AssetClass, Timeframe


class SparkSpreadStrategyConfig(Config):
    electricity_symbol: str = "ELEC"
    gas_symbol: str = "NG"
    heat_rate: float = 7.0
    lookback: int = 252
    entry_z: float = 1.5
    exit_z: float = 0.5

    @computed_field
    @property
    def symbols(self) -> list[str]:
        return [self.electricity_symbol, self.gas_symbol]


class SparkSpreadStrategy(Strategy[SparkSpreadStrategyConfig]):
    """Spark Spread Trading (Section 14.4).

    Trade the spark spread = electricity price - heat_rate * gas price.

    The strategy uses a z-score approach:
    - Wide spark spread (high z-score): sell the spread (expect compression).
    - Narrow/negative spark spread (low z-score): buy the spread.

    Data expectations:
        data[electricity_symbol]: Electricity price data (e.g., PJM hub).
        data[gas_symbol]: Natural gas price data (e.g., Henry Hub).

    Parameters
    ----------
    symbols : list[str]
        [electricity_symbol, gas_symbol].
    electricity_symbol : str
        Electricity price symbol.
    gas_symbol : str
        Natural gas price symbol.
    heat_rate : float
        Heat rate conversion factor (default 7.0 MMBtu/MWh).
    lookback : int
        Z-score lookback window (default 252).
    entry_z : float
        Z-score threshold to enter (default 1.5).
    exit_z : float
        Z-score threshold to exit (default 0.5).
    """

    name: str = "Spark Spread (14.4)"
    asset_classes: list[AssetClass] = [AssetClass.COMMODITY, AssetClass.FUTURE]

    def generate_signals(
        self, data: dict[str, pd.DataFrame], **kwargs: Any
    ) -> list[Signal]:
        signals: list[Signal] = []
        now = datetime.now()

        elec_df = data.get(self.config.electricity_symbol)
        gas_df = data.get(self.config.gas_symbol)

        if elec_df is None or gas_df is None:
            return signals

        # Align data
        common = elec_df.index.intersection(gas_df.index)
        if len(common) < self.config.lookback:
            return signals

        elec_price = elec_df["Close"].loc[common]
        gas_price = gas_df["Close"].loc[common]

        # Compute spark spread
        spark_spread = elec_price - self.config.heat_rate * gas_price

        # Z-score
        rolling_mean = spark_spread.rolling(self.config.lookback).mean()
        rolling_std = spark_spread.rolling(self.config.lookback).std()

        current = spark_spread.iloc[-1]
        mean_val = rolling_mean.iloc[-1]
        std_val = rolling_std.iloc[-1]

        if std_val <= 0 or np.isnan(std_val):
            return signals

        z_score = (current - mean_val) / std_val

        if z_score > self.config.entry_z:
            # Spread is wide: sell (short electricity, long gas)
            strength = float(min((z_score - self.config.entry_z) / 2.0, 1.0))
            legs = [
                SignalLeg(
                    symbol=self.config.electricity_symbol,
                    signal_type=SignalType.SHORT,
                    ratio=1.0,
                    metadata={"role": "short_electricity"},
                ),
                SignalLeg(
                    symbol=self.config.gas_symbol,
                    signal_type=SignalType.LONG,
                    ratio=self.config.heat_rate,
                    metadata={"role": "long_gas", "heat_rate": self.config.heat_rate},
                ),
            ]
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.electricity_symbol,
                    signal_type=SignalType.SHORT,
                    strength=strength,
                    legs=legs,
                    metadata={
                        "strategy": "spark_spread_sell",
                        "spark_spread": float(current),
                        "z_score": float(z_score),
                        "heat_rate": self.config.heat_rate,
                    },
                )
            )
        elif z_score < -self.config.entry_z:
            # Spread is narrow: buy (long electricity, short gas)
            strength = float(min((abs(z_score) - self.config.entry_z) / 2.0, 1.0))
            legs = [
                SignalLeg(
                    symbol=self.config.electricity_symbol,
                    signal_type=SignalType.LONG,
                    ratio=1.0,
                    metadata={"role": "long_electricity"},
                ),
                SignalLeg(
                    symbol=self.config.gas_symbol,
                    signal_type=SignalType.SHORT,
                    ratio=self.config.heat_rate,
                    metadata={"role": "short_gas", "heat_rate": self.config.heat_rate},
                ),
            ]
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.electricity_symbol,
                    signal_type=SignalType.LONG,
                    strength=strength,
                    legs=legs,
                    metadata={
                        "strategy": "spark_spread_buy",
                        "spark_spread": float(current),
                        "z_score": float(z_score),
                        "heat_rate": self.config.heat_rate,
                    },
                )
            )
        elif abs(z_score) < self.config.exit_z:
            signals.append(
                Signal(
                    timestamp=now,
                    symbol=self.config.electricity_symbol,
                    signal_type=SignalType.EXIT,
                    strength=0.5,
                    metadata={
                        "reason": "spread_normalized",
                        "z_score": float(z_score),
                    },
                )
            )

        return signals

    def required_data(self) -> DataRequirements:
        return DataRequirements(
            symbols=[self.config.electricity_symbol, self.config.gas_symbol],
            timeframe=Timeframe.DAILY,
            lookback_days=self.config.lookback + 10,
        )

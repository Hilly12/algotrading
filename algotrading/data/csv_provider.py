"""CSV/Parquet file-based data provider for backtesting."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from ..core.types import Timeframe
from .base import DataProvider


class CSVDataProvider(DataProvider):
    """Data provider that reads from local CSV or Parquet files.

    Expected file naming: {data_dir}/{symbol}.csv or {symbol}.parquet
    Expected columns: Date (or index), Open, High, Low, Close, Volume
    """

    def __init__(self, data_dir: str | Path) -> None:
        self.data_dir = Path(data_dir)
        self._cache: dict[str, pd.DataFrame] = {}

    def get_bars(
        self,
        symbol: str,
        timeframe: Timeframe = Timeframe.DAILY,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        if symbol in self._cache:
            df = self._cache[symbol]
        else:
            df = self._load_file(symbol)
            self._cache[symbol] = df

        if df.empty:
            return df

        if start:
            df = df[df.index >= pd.Timestamp(start)]
        if end:
            df = df[df.index <= pd.Timestamp(end)]

        return df

    def get_multiple_bars(
        self,
        symbols: list[str],
        timeframe: Timeframe = Timeframe.DAILY,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> dict[str, pd.DataFrame]:
        result = {}
        for symbol in symbols:
            df = self.get_bars(symbol, timeframe, start, end)
            if not df.empty:
                result[symbol] = df
        return result

    def _load_file(self, symbol: str) -> pd.DataFrame:
        csv_path = self.data_dir / f"{symbol}.csv"
        parquet_path = self.data_dir / f"{symbol}.parquet"

        if parquet_path.exists():
            df = pd.read_parquet(parquet_path)
        elif csv_path.exists():
            df = pd.read_csv(csv_path, parse_dates=True, index_col=0)
        else:
            return pd.DataFrame()

        # Normalize columns
        col_map = {}
        for col in df.columns:
            lower = col.lower()
            if lower in ("open", "o"):
                col_map[col] = "Open"
            elif lower in ("high", "h"):
                col_map[col] = "High"
            elif lower in ("low", "l"):
                col_map[col] = "Low"
            elif lower in ("close", "c", "adj close", "adj_close"):
                col_map[col] = "Close"
            elif lower in ("volume", "vol", "v"):
                col_map[col] = "Volume"
        df = df.rename(columns=col_map)

        required = ["Open", "High", "Low", "Close"]
        if not all(c in df.columns for c in required):
            return pd.DataFrame()

        if "Volume" not in df.columns:
            df["Volume"] = 0

        df = df[["Open", "High", "Low", "Close", "Volume"]]
        df.index = pd.DatetimeIndex(df.index)
        df = df.sort_index()
        return df

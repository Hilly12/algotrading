"""Yahoo Finance data provider using yfinance."""

from __future__ import annotations

from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

from ..core.types import OptionChain, OptionQuote, Timeframe
from .base import DataProvider

_TF_MAP = {
    Timeframe.MINUTE_1: "1m",
    Timeframe.MINUTE_5: "5m",
    Timeframe.MINUTE_15: "15m",
    Timeframe.MINUTE_30: "30m",
    Timeframe.HOUR_1: "1h",
    Timeframe.HOUR_4: "60m",  # yfinance doesn't have 4h directly
    Timeframe.DAILY: "1d",
    Timeframe.WEEKLY: "1wk",
    Timeframe.MONTHLY: "1mo",
}


class YahooDataProvider(DataProvider):
    """Data provider backed by Yahoo Finance (via yfinance).

    Good for daily/weekly historical data on stocks, ETFs, indexes, futures, crypto.
    Free but rate-limited; best suited for backtesting with daily bars.
    """

    def __init__(self, cache: bool = True) -> None:
        self._cache: dict[str, pd.DataFrame] | None = {} if cache else None

    def get_bars(
        self,
        symbol: str,
        timeframe: Timeframe = Timeframe.DAILY,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        cache_key = f"{symbol}_{timeframe.value}_{start}_{end}"
        if self._cache is not None and cache_key in self._cache:
            return self._cache[cache_key]

        if start is None:
            start = datetime.now() - timedelta(days=365 * 5)
        if end is None:
            end = datetime.now()

        interval = _TF_MAP.get(timeframe, "1d")
        ticker = yf.Ticker(symbol)
        df = ticker.history(start=start, end=end, interval=interval)

        if df.empty:
            return pd.DataFrame()

        # Normalize columns
        df = df.rename(
            columns={
                "Open": "Open",
                "High": "High",
                "Low": "Low",
                "Close": "Close",
                "Volume": "Volume",
            }
        )
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.index = pd.DatetimeIndex(df.index)
        df.index = df.index.tz_localize(None)

        if self._cache is not None:
            self._cache[cache_key] = df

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

    def get_option_chain(
        self, symbol: str, expiry: datetime | None = None
    ) -> OptionChain | None:
        ticker = yf.Ticker(symbol)
        try:
            expirations = ticker.options
        except Exception:
            return None

        if not expirations:
            return None

        if expiry:
            target = expiry.strftime("%Y-%m-%d")
            exp_str = min(
                expirations, key=lambda e: abs(pd.Timestamp(e) - pd.Timestamp(target))
            )
        else:
            exp_str = expirations[0]

        chain = ticker.option_chain(exp_str)
        quotes: list[OptionQuote] = []

        for _, row in chain.calls.iterrows():
            quotes.append(
                OptionQuote(
                    symbol=row.get("contractSymbol", ""),
                    underlying=symbol,
                    strike=float(row["strike"]),
                    expiry=pd.Timestamp(exp_str).to_pydatetime(),
                    option_type="call",
                    bid=float(row.get("bid", 0)),
                    ask=float(row.get("ask", 0)),
                    last=float(row.get("lastPrice", 0)),
                    volume=int(row.get("volume", 0) or 0),
                    open_interest=int(row.get("openInterest", 0) or 0),
                    implied_vol=float(row.get("impliedVolatility", 0) or 0),
                )
            )

        for _, row in chain.puts.iterrows():
            quotes.append(
                OptionQuote(
                    symbol=row.get("contractSymbol", ""),
                    underlying=symbol,
                    strike=float(row["strike"]),
                    expiry=pd.Timestamp(exp_str).to_pydatetime(),
                    option_type="put",
                    bid=float(row.get("bid", 0)),
                    ask=float(row.get("ask", 0)),
                    last=float(row.get("lastPrice", 0)),
                    volume=int(row.get("volume", 0) or 0),
                    open_interest=int(row.get("openInterest", 0) or 0),
                    implied_vol=float(row.get("impliedVolatility", 0) or 0),
                )
            )

        return OptionChain(
            underlying=symbol,
            timestamp=datetime.now(),
            quotes=quotes,
        )

    def get_fundamentals(self, symbol: str) -> dict:
        ticker = yf.Ticker(symbol)
        try:
            info = ticker.info
            return info if isinstance(info, dict) else {}
        except Exception:
            return {}

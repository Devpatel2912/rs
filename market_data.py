"""
Daily market-data snapshot for on-demand screening.

The daily job (main.py) adds every stock's cleaned OHLCV history to a
MarketDataBuilder, which aligns all stocks on one trading calendar and
saves them as plain numpy arrays (one file). The API server loads that
file into memory and calculates any filter the frontend asks for.

Alignment rules
  * Calendar = all dates present in any benchmark table (NSE sessions),
    limited to the last MARKET_DATA_HISTORY_DAYS sessions.
  * A stock with no bar on a session (suspension / data gap) keeps its
    previous close for price-based indicators; its volume for that
    session is treated as missing (not zero) for volume averages and
    as zero for OBV / PVT.
  * Sessions before a stock's first bar stay empty, so indicators that
    need more history than the stock has return no value.
  * All-time high / low use the stock's complete history.
"""

import logging
import os

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

PRICE_FIELDS = ("high", "low", "close", "volume")


class MarketDataBuilder:
    def __init__(self, benchmark_data, history_days):
        calendar = pd.DatetimeIndex([])
        for df in benchmark_data.values():
            calendar = calendar.union(df.index)
        self.calendar = calendar.sort_values()[-history_days:]
        self.benchmark_data = benchmark_data
        self.symbols = []
        self.columns = {field: [] for field in PRICE_FIELDS}
        self.all_time_high = []
        self.all_time_low = []

    def add(self, symbol, stock_data):
        """stock_data: cleaned DataFrame indexed by date (data_loader)."""
        df = stock_data[["high", "low", "close", "volume"]]
        df = df[(df["close"] > 0) & df["close"].notna()]
        df = df.loc[: self.calendar[-1]]
        if df.empty:
            return

        aligned = df.reindex(self.calendar)
        if aligned["close"].notna().sum() == 0:
            return

        self.symbols.append(symbol)
        for field in PRICE_FIELDS:
            self.columns[field].append(aligned[field].to_numpy(dtype=float))
        self.all_time_high.append(np.nanmax(df["high"].to_numpy(dtype=float)))
        self.all_time_low.append(np.nanmin(df["low"].to_numpy(dtype=float)))

    def save(self, path):
        if not self.symbols:
            raise RuntimeError("No stocks added to market data.")

        bench_names = list(self.benchmark_data)
        bench_close = np.column_stack([
            self.benchmark_data[name]["close"]
            .reindex(self.calendar)
            .ffill()
            .to_numpy(dtype=float)
            for name in bench_names
        ])

        arrays = {
            "dates": self.calendar.values.astype("datetime64[ns]").view("int64"),
            "symbols": np.array(self.symbols, dtype=str),
            "benchmarks": np.array(bench_names, dtype=str),
            "benchmark_close": bench_close,
            "all_time_high": np.array(self.all_time_high, dtype=float),
            "all_time_low": np.array(self.all_time_low, dtype=float),
        }
        for field in PRICE_FIELDS:
            arrays[field] = np.column_stack(self.columns[field])

        path = os.fspath(path)
        tmp = path + ".tmp.npz"
        np.savez(tmp, **arrays)
        os.replace(tmp, path)
        logger.info(
            "Market data saved: %s stocks x %s sessions (%s to %s) -> %s",
            len(self.symbols),
            len(self.calendar),
            self.calendar[0].date(),
            self.calendar[-1].date(),
            path,
        )


def load_market_data(path):
    """Return a dict of numpy arrays saved by MarketDataBuilder.save."""
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}

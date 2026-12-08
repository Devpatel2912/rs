
import numpy as np
import pandas as pd

from config import (
    ATR_PERIOD,
    EMA_PERIODS,
    LOOKBACK_52W,
    ROC_PERIODS,
    VOLUME_AVERAGE_PERIOD,
)


def calculate_stock_indicators(stock: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate stock-only indicators using OHLCV data.
    Includes OBV and PVT.
    """
    required = ["open", "high", "low", "close", "volume"]
    missing = [column for column in required if column not in stock.columns]

    if missing:
        raise ValueError(f"Stock data missing columns: {missing}")

    df = stock.copy().sort_index()
    df.index = pd.to_datetime(df.index).normalize()
    df = df[~df.index.duplicated(keep="last")]

    for column in required:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["high", "low", "close", "volume"])
    df = df[df["close"] > 0]

    if df.empty:
        raise ValueError("No valid stock OHLCV rows")

    result = pd.DataFrame(index=df.index)
    close = df["close"]
    volume = df["volume"]

    result["close"] = close
    # Actual traded volume for each trading day (latest row is published).
    result["volume"] = volume
    result["chg_pct"] = close.pct_change() * 100

    # Rate of change
    for label, period in ROC_PERIODS.items():
        result[f"roc_{label}"] = close.pct_change(period) * 100

    # Exponential moving averages
    for period in EMA_PERIODS:
        ema = close.ewm(
            span=period,
            adjust=False,
            min_periods=period,
        ).mean()

        result[f"ema_{period}"] = ema
        result[f"above_ema_{period}"] = close > ema

    # EMA structure and trend conditions
    result["ema_stacked"] = (
        (result["ema_20"] > result["ema_50"])
        & (result["ema_50"] > result["ema_100"])
        & (result["ema_100"] > result["ema_200"])
    )

    result["ema_200_rising"] = (
        result["ema_200"] > result["ema_200"].shift(21)
    )

    bullish = (
        (close > result["ema_20"])
        & (result["ema_20"] > result["ema_50"])
        & (result["ema_50"] > result["ema_100"])
        & (result["ema_100"] > result["ema_200"])
    )

    bearish = (
        (close < result["ema_20"])
        & (result["ema_20"] < result["ema_50"])
        & (result["ema_50"] < result["ema_100"])
        & (result["ema_100"] < result["ema_200"])
    )

    result["trend_status"] = np.select(
        [bullish.fillna(False), bearish.fillna(False)],
        ["Uptrend", "Downtrend"],
        default="Sideways",
    )

    # 52-week price range
    high_52w = df["high"].rolling(
        LOOKBACK_52W,
        min_periods=LOOKBACK_52W,
    ).max()

    low_52w = df["low"].rolling(
        LOOKBACK_52W,
        min_periods=LOOKBACK_52W,
    ).min()

    result["high_52w"] = high_52w
    result["low_52w"] = low_52w

    result["pct_from_52w_high"] = (
        close / high_52w - 1
    ) * 100

    result["pct_above_52w_low"] = (
        close / low_52w - 1
    ) * 100

    price_range = high_52w - low_52w

    result["range_position"] = (
        (close - low_52w) / price_range * 100
    ).where(price_range != 0)

    result["at_52w_high"] = close >= high_52w
    result["at_52w_low"] = close <= low_52w

    # Volume and turnover
    result["avg_volume_20"] = volume.rolling(
        VOLUME_AVERAGE_PERIOD,
        min_periods=VOLUME_AVERAGE_PERIOD,
    ).mean()

    result["median_vol_1y"] = volume.rolling(
        LOOKBACK_52W,
        min_periods=LOOKBACK_52W,
    ).median()

    result["avg_vol_1y"] = volume.rolling(
        LOOKBACK_52W,
        min_periods=LOOKBACK_52W,
    ).mean()

    turnover = close * volume

    result["median_turnover_cr"] = (
        turnover.rolling(
            LOOKBACK_52W,
            min_periods=LOOKBACK_52W,
        ).median() / 10_000_000
    )

    result["volume_ema_20"] = volume.ewm(
        span=20,
        adjust=False,
        min_periods=20,
    ).mean()

    result["rvol_20"] = volume / result["volume_ema_20"]

    # On-Balance Volume (OBV)
    # Up day: add volume
    # Down day: subtract volume
    # Unchanged day: retain previous OBV
    price_direction = np.sign(close.diff()).fillna(0)

    result["obv"] = (
        price_direction * volume
    ).cumsum()

    # Price Volume Trend (PVT)
    # Cumulative volume weighted by percentage price change
    price_change = close.pct_change().fillna(0)

    result["pvt"] = (
        price_change * volume
    ).cumsum()

    # ATR using Wilder-style exponential smoothing
    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    result["atr_14"] = true_range.ewm(
        alpha=1 / ATR_PERIOD,
        adjust=False,
        min_periods=ATR_PERIOD,
    ).mean()

    result["atr_pct"] = (
        result["atr_14"] / close * 100
    )

    result.index.name = "date"

    return result


def calculate_benchmark_relative_metrics(
    stock_close: pd.Series,
    benchmark_close: pd.Series,
) -> pd.DataFrame:
    """
    Calculate relative returns, RS Line and Mansfield RS.
    """

    aligned = pd.concat(
        [
            stock_close.rename("stock_close"),
            benchmark_close.rename("benchmark_close"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    aligned = aligned[
        (aligned["stock_close"] > 0)
        & (aligned["benchmark_close"] > 0)
    ].sort_index()

    if aligned.empty:
        return pd.DataFrame(
            index=pd.DatetimeIndex([], name="date")
        )

    result = pd.DataFrame(index=aligned.index)

    for label, period in ROC_PERIODS.items():
        stock_return = aligned["stock_close"].pct_change(period)
        benchmark_return = aligned["benchmark_close"].pct_change(period)

        result[f"rs_{label}"] = (
            ((1 + stock_return) / (1 + benchmark_return)) - 1
        ) * 100

    # RS Line
    result["rs_line"] = (
        aligned["stock_close"] / aligned["benchmark_close"]
    )

    # Mansfield Relative Strength
    average_rs = result["rs_line"].rolling(
        LOOKBACK_52W,
        min_periods=LOOKBACK_52W,
    ).mean()

    result["mansfield_rs"] = (
        (result["rs_line"] / average_rs - 1) * 100
    )

    # RS Line 52-week high
    highest_rs = result["rs_line"].rolling(
        LOOKBACK_52W,
        min_periods=LOOKBACK_52W,
    ).max()

    result["rs_line_new_high"] = (
        result["rs_line"] >= highest_rs
    )

    result.index.name = "date"

    return result


# Compatibility wrapper
def calculate_stock_metrics(
    stock_data: pd.DataFrame,
    benchmark_data: pd.DataFrame,
) -> pd.DataFrame:

    stock_metrics = calculate_stock_indicators(stock_data)

    relative_metrics = calculate_benchmark_relative_metrics(
        stock_data["close"],
        benchmark_data["close"],
    )

    return stock_metrics.join(
        relative_metrics,
        how="left",
    )


# ---------------------------------------------------------------------------
# Fast snapshot versions
# ---------------------------------------------------------------------------
# The screener publishes one row per stock (the benchmark's latest date).
# These functions return the same values as calculate_stock_indicators /
# calculate_benchmark_relative_metrics, but only for the requested dates
# and using plain numpy arrays. Path-dependent indicators (EMA, OBV, PVT,
# ATR) are still computed over the full history so their values are
# identical; rolling-window indicators are computed only on the trailing
# window they need.

_STOCK_COLUMNS = None


def _stock_columns():
    global _STOCK_COLUMNS
    if _STOCK_COLUMNS is None:
        probe = pd.DataFrame(
            {c: [1.0, 1.0] for c in ["open", "high", "low", "close", "volume"]},
            index=pd.to_datetime(["2000-01-03", "2000-01-04"]),
        )
        _STOCK_COLUMNS = list(calculate_stock_indicators(probe).columns)
    return _STOCK_COLUMNS


def _ewm(values, **kwargs):
    return pd.Series(values, copy=False).ewm(adjust=False, **kwargs).mean().to_numpy()


def _pct(values, position, period):
    """Same arithmetic as Series.pct_change(period) at one position."""
    if position < period:
        return np.nan
    return values[position] / values[position - period] - 1


def _window(values, position, window):
    if position + 1 < window:
        return None
    return values[position + 1 - window: position + 1]


def date_keys(index):
    """DatetimeIndex -> int64 nanoseconds (unit-independent)."""
    return np.asarray(index.values.astype("datetime64[ns]").view("int64"))


def prepare_stock_arrays(stock: pd.DataFrame):
    """
    Apply the same cleaning as calculate_stock_indicators and return
    plain arrays: dict(dates, open, high, low, close, volume).
    """
    df = stock
    if not (df.index.is_monotonic_increasing and df.index.is_unique):
        df = df.sort_index(kind="mergesort")
        df = df[~df.index.duplicated(keep="last")]

    arrays = {
        column: df[column].to_numpy(dtype=float)
        for column in ["open", "high", "low", "close", "volume"]
    }
    mask = (
        ~np.isnan(arrays["high"])
        & ~np.isnan(arrays["low"])
        & ~np.isnan(arrays["close"])
        & ~np.isnan(arrays["volume"])
    )
    mask &= np.where(mask, arrays["close"], 0) > 0

    out = {column: values[mask] for column, values in arrays.items()}
    out["dates"] = date_keys(df.index)[mask]
    return out


def calculate_stock_snapshot(arrays, as_of_dates) -> dict:
    """
    {as_of_date: row_dict} equal to
    calculate_stock_indicators(stock).loc[as_of_date] for each date
    present in the cleaned history.
    """
    dates = arrays["dates"]
    if len(dates) == 0:
        raise ValueError("No valid stock OHLCV rows")

    targets = {}
    for as_of in as_of_dates:
        key = pd.Timestamp(as_of).as_unit("ns").value
        i = int(np.searchsorted(dates, key))
        if i < len(dates) and dates[i] == key:
            targets[as_of] = i
    if not targets:
        return {}

    last = max(targets.values()) + 1  # nothing after this is needed
    close = arrays["close"][:last]
    volume = arrays["volume"][:last]
    high = arrays["high"][:last]
    low = arrays["low"][:last]

    emas = {
        period: _ewm(close, span=period, min_periods=period)
        for period in EMA_PERIODS
    }
    volume_ema_20 = _ewm(volume, span=20, min_periods=20)

    diff = np.empty_like(close)
    diff[0] = np.nan
    diff[1:] = close[1:] - close[:-1]
    direction = np.nan_to_num(np.sign(diff), nan=0.0)
    obv = np.cumsum(direction * volume)

    change = np.empty_like(close)
    change[0] = 0.0
    change[1:] = close[1:] / close[:-1] - 1
    pvt = np.cumsum(change * volume)

    previous_close = np.empty_like(close)
    previous_close[0] = np.nan
    previous_close[1:] = close[:-1]
    true_range = np.fmax(
        np.fmax(high - low, np.abs(high - previous_close)),
        np.abs(low - previous_close),
    )
    atr = _ewm(true_range, alpha=1 / ATR_PERIOD, min_periods=ATR_PERIOD)

    result = {}
    for as_of, i in targets.items():
        c = close[i]
        v = volume[i]
        row = {"close": c, "volume": v, "chg_pct": _pct(close, i, 1) * 100}

        for label, period in ROC_PERIODS.items():
            row[f"roc_{label}"] = _pct(close, i, period) * 100

        for period in EMA_PERIODS:
            ema = emas[period][i]
            row[f"ema_{period}"] = ema
            row[f"above_ema_{period}"] = bool(c > ema)

        e20, e50, e100, e200 = (emas[p][i] for p in (20, 50, 100, 200))
        row["ema_stacked"] = bool(e20 > e50 and e50 > e100 and e100 > e200)
        row["ema_200_rising"] = bool(i >= 21 and e200 > emas[200][i - 21])

        bullish = c > e20 and e20 > e50 and e50 > e100 and e100 > e200
        bearish = c < e20 and e20 < e50 and e50 < e100 and e100 < e200
        row["trend_status"] = (
            "Uptrend" if bullish else ("Downtrend" if bearish else "Sideways")
        )

        high_win = _window(high, i, LOOKBACK_52W)
        low_win = _window(low, i, LOOKBACK_52W)
        high_52w = high_win.max() if high_win is not None else np.nan
        low_52w = low_win.min() if low_win is not None else np.nan
        row["high_52w"] = high_52w
        row["low_52w"] = low_52w
        row["pct_from_52w_high"] = (c / high_52w - 1) * 100
        row["pct_above_52w_low"] = (c / low_52w - 1) * 100
        price_range = high_52w - low_52w
        row["range_position"] = (
            (c - low_52w) / price_range * 100 if price_range != 0 else np.nan
        )
        row["at_52w_high"] = bool(c >= high_52w)
        row["at_52w_low"] = bool(c <= low_52w)

        vol_20 = _window(volume, i, VOLUME_AVERAGE_PERIOD)
        row["avg_volume_20"] = vol_20.mean() if vol_20 is not None else np.nan

        vol_1y = _window(volume, i, LOOKBACK_52W)
        if vol_1y is not None:
            close_1y = _window(close, i, LOOKBACK_52W)
            row["median_vol_1y"] = np.median(vol_1y)
            row["avg_vol_1y"] = vol_1y.mean()
            row["median_turnover_cr"] = np.median(close_1y * vol_1y) / 10_000_000
        else:
            row["median_vol_1y"] = np.nan
            row["avg_vol_1y"] = np.nan
            row["median_turnover_cr"] = np.nan

        row["volume_ema_20"] = volume_ema_20[i]
        row["rvol_20"] = v / volume_ema_20[i]
        row["obv"] = obv[i]
        row["pvt"] = pvt[i]
        row["atr_14"] = atr[i]
        row["atr_pct"] = atr[i] / c * 100

        result[as_of] = {column: row[column] for column in _stock_columns()}

    return result


def prepare_benchmark_arrays(benchmark_close: pd.Series):
    benchmark_close = benchmark_close.dropna()
    benchmark_close = benchmark_close[benchmark_close > 0].sort_index()
    return date_keys(benchmark_close.index), benchmark_close.to_numpy(dtype=float)


def calculate_relative_snapshot(stock_arrays, benchmark_arrays, as_of_date):
    """
    calculate_benchmark_relative_metrics(...).loc[as_of_date] as a dict,
    or None if as_of_date is not in the aligned (inner-joined) history.
    """
    key = pd.Timestamp(as_of_date).as_unit("ns").value
    s_dates = stock_arrays["dates"]
    s_close = stock_arrays["close"]
    b_dates, b_close = benchmark_arrays

    end = int(np.searchsorted(s_dates, key, side="right"))
    if end == 0 or s_dates[end - 1] != key:
        return None

    # Inner join on dates (only the trailing window is needed).
    need = max(max(ROC_PERIODS.values()), LOOKBACK_52W) + 1
    start = max(0, end - need * 2 - 50)
    while True:
        sd = s_dates[start:end]
        pos = np.searchsorted(b_dates, sd)
        pos_clipped = np.minimum(pos, len(b_dates) - 1)
        match = (pos < len(b_dates)) & (b_dates[pos_clipped] == sd)
        if match.sum() >= need or start == 0:
            break
        start = max(0, start - need * 4)

    if not match.any() or not match[-1]:
        return None

    s = s_close[start:end][match][-need:]
    b = b_close[pos_clipped[match]][-need:]
    i = len(s) - 1

    row = {}
    for label, period in ROC_PERIODS.items():
        stock_return = _pct(s, i, period)
        benchmark_return = _pct(b, i, period)
        row[f"rs_{label}"] = (((1 + stock_return) / (1 + benchmark_return)) - 1) * 100

    rs_line = s / b
    row["rs_line"] = rs_line[i]

    window = _window(rs_line, i, LOOKBACK_52W)
    if window is not None:
        row["mansfield_rs"] = (rs_line[i] / window.mean() - 1) * 100
        row["rs_line_new_high"] = bool(rs_line[i] >= window.max())
    else:
        row["mansfield_rs"] = np.nan
        row["rs_line_new_high"] = False

    return row

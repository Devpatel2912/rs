"""
On-demand screener engine.

Loads the daily market-data file (see market_data.py) and calculates any
supported metric for every stock at once, for the latest session. Every
metric returns one value per stock; filters then compare those values.

Metric specs are plain dicts, e.g.
    {"metric": "roc", "unit": "W", "period": 13}
    {"metric": "price_vs_ema", "left_ema": None, "ema_period": 50}
    {"metric": "rsi", "timeframe": "D", "period": 14}
    {"metric": "obv", "compare": "ema", "unit": "D", "period": 20}
"""

import os
import threading
import warnings

import numpy as np
import pandas as pd

from market_data import load_market_data

DAYS_PER_UNIT = {"D": 1, "W": 5, "M": 21}

BENCHMARK_METRICS = {"rs", "mansfield_rs", "rs_line"}

# What each metric returns (shown in /meta for the frontend).
METRIC_INFO = {
    "close": {"label": "Price (Close)", "unit": "Rs"},
    "roc": {"label": "ROC", "unit": "%", "needs": ["unit", "period"]},
    "rs": {"label": "RS (relative return vs benchmark)", "unit": "%",
           "needs": ["unit", "period"]},
    "mansfield_rs": {"label": "Mansfield RS", "unit": "%",
                     "needs": ["unit", "period"]},
    "price_vs_ema": {"label": "Price (EMA): left / EMA - 1", "unit": "%",
                     "needs": ["ema_period"], "optional": ["left_ema"]},
    "avg_volume": {"label": "Average Daily Volume", "unit": "shares",
                   "needs": ["unit", "period"]},
    "avg_turnover": {"label": "Average Turnover", "unit": "Rs Cr",
                     "needs": ["unit", "period"]},
    "rvol": {"label": "Relative Volume (today / avg of previous N days)",
             "unit": "x", "needs": ["unit", "period"]},
    "rsi": {"label": "RSI", "unit": "0-100", "needs": ["timeframe", "period"]},
    "rs_line": {"label": "RS Line vs its own EMA / N ago / N high / N low",
                "unit": "%", "needs": ["compare", "unit", "period"]},
    "from_high": {"label": "% from High (N period or all-time)", "unit": "%",
                  "needs": ["unit", "period"]},
    "from_low": {"label": "% above Low (N period or all-time)", "unit": "%",
                 "needs": ["unit", "period"]},
    "obv": {"label": "OBV vs its own EMA / N ago / N high / N low",
            "unit": "days of average volume",
            "needs": ["compare", "unit", "period"]},
    "pvt": {"label": "PVT vs its own EMA / N ago / N high / N low",
            "unit": "days of average volume",
            "needs": ["compare", "unit", "period"]},
}

OPERATORS = {">", ">=", "<", "<=", "between", "above", "below"}


class ScreenError(ValueError):
    """Bad request (shown to the frontend as HTTP 400)."""


def _ewm_last(matrix, **kwargs):
    """Last row of an adjust=False EWM over each column."""
    frame = pd.DataFrame(matrix, copy=False)
    return frame.ewm(adjust=False, **kwargs).mean().to_numpy()[-1]


def _rsi_last(closes, period):
    delta = np.diff(closes, axis=0)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    missing = np.isnan(delta)
    gain[missing] = np.nan
    loss[missing] = np.nan
    avg_gain = _ewm_last(gain, alpha=1 / period, min_periods=period)
    avg_loss = _ewm_last(loss, alpha=1 / period, min_periods=period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    rsi = np.where((avg_loss == 0) & ~np.isnan(avg_gain), 100.0, rsi)
    return rsi


class ScreenerEngine:
    def __init__(self, market_data_file, universes):
        self.path = os.fspath(market_data_file)
        self.universe_symbols = universes
        self._lock = threading.Lock()
        self._mtime = None
        self._load()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------

    def _load(self):
        data = load_market_data(self.path)
        self._mtime = os.path.getmtime(self.path)

        self.dates = pd.DatetimeIndex(data["dates"].astype("datetime64[ns]"))
        self.as_of = self.dates[-1]
        self.symbols = data["symbols"]
        self.symbol_index = {s: i for i, s in enumerate(self.symbols)}

        close_raw = data["close"]
        self.listed = np.maximum.accumulate(~np.isnan(close_raw), axis=0)
        self.has_latest = ~np.isnan(close_raw[-1])
        self.close = pd.DataFrame(close_raw, copy=False).ffill().to_numpy()
        self.high = data["high"]
        self.low = data["low"]
        self.volume = data["volume"]
        self.all_time_high = data["all_time_high"]
        self.all_time_low = data["all_time_low"]

        self.benchmarks = {
            name: data["benchmark_close"][:, i]
            for i, name in enumerate(data["benchmarks"])
        }

        # Cumulative indicators (missing sessions contribute nothing).
        volume0 = np.nan_to_num(self.volume, nan=0.0)
        previous = np.vstack([np.full(self.close.shape[1], np.nan), self.close[:-1]])
        direction = np.nan_to_num(np.sign(self.close - previous), nan=0.0)
        change = np.nan_to_num(self.close / previous - 1, nan=0.0)
        self.obv = np.cumsum(direction * volume0, axis=0)
        self.pvt = np.cumsum(change * volume0, axis=0)
        self.obv[~self.listed] = np.nan
        self.pvt[~self.listed] = np.nan

        # Week-end positions for weekly RSI (last session of each week).
        week = (self.dates - pd.to_timedelta(self.dates.weekday, unit="D")).normalize()
        week = week.to_numpy()
        self.week_end_positions = np.flatnonzero(
            np.append(week[1:] != week[:-1], True)
        )

        self.universe_masks = {}
        for name, symbols in self.universe_symbols.items():
            mask = np.zeros(len(self.symbols), dtype=bool)
            for s in symbols:
                i = self.symbol_index.get(s)
                if i is not None:
                    mask[i] = True
            self.universe_masks[name] = mask

        self._cache = {}

    def refresh_if_changed(self):
        """Reload when the daily job has written a new market-data file."""
        try:
            mtime = os.path.getmtime(self.path)
        except OSError:
            return
        if mtime != self._mtime:
            with self._lock:
                if mtime != self._mtime:
                    self._load()

    def meta(self):
        return {
            "as_of": str(self.as_of.date()),
            "stocks": int(len(self.symbols)),
            "sessions": int(len(self.dates)),
            "universes": list(self.universe_masks),
            "benchmarks": list(self.benchmarks),
            "metrics": METRIC_INFO,
            "operators": sorted(OPERATORS),
            "units": {"D": "days", "W": "weeks (5 sessions)",
                      "M": "months (21 sessions)", "ALL": "all-time (from_high / from_low only)"},
            "max_days": int(len(self.dates) - 1),
        }

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _days(self, spec, allow_all=False):
        unit = (spec.get("unit") or "").upper()
        if allow_all and unit == "ALL":
            return None
        if unit not in DAYS_PER_UNIT:
            raise ScreenError(f"{spec['metric']}: unit must be D, W or M"
                              + (" or ALL" if allow_all else ""))
        period = spec.get("period")
        if not isinstance(period, int) or period < 1:
            raise ScreenError(f"{spec['metric']}: period must be a positive whole number")
        days = period * DAYS_PER_UNIT[unit]
        if days >= len(self.dates):
            raise ScreenError(
                f"{spec['metric']}: {period}{unit} needs {days} sessions; "
                f"only {len(self.dates) - 1} are available"
            )
        return days

    def _window_complete(self, days):
        """True for stocks listed for the whole trailing window."""
        return self.listed[-days]

    def _benchmark(self, benchmark):
        if benchmark not in self.benchmarks:
            raise ScreenError(
                f"Unknown benchmark '{benchmark}'. Use one of: {list(self.benchmarks)}"
            )
        return self.benchmarks[benchmark]

    @staticmethod
    def label(spec):
        m = spec["metric"]
        unit = (spec.get("unit") or "").lower()
        period = spec.get("period")
        if m == "close":
            return "close"
        if m == "price_vs_ema":
            left = f"ema{spec['left_ema']}" if spec.get("left_ema") else "close"
            return f"{left}_vs_ema{spec['ema_period']}"
        if m == "rsi":
            return f"rsi_{period}_{(spec.get('timeframe') or 'D').lower()}"
        if m in ("rs_line", "obv", "pvt"):
            return f"{m}_vs_{spec.get('compare')}_{period}{unit}"
        if m in ("from_high", "from_low") and unit == "all":
            return f"{m}_all_time"
        return f"{m}_{period}{unit}"

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    def metric(self, spec, benchmark=None):
        m = spec.get("metric")
        if m not in METRIC_INFO:
            raise ScreenError(f"Unknown metric '{m}'. Use one of: {list(METRIC_INFO)}")
        key = (repr(sorted(spec.items())), benchmark if m in BENCHMARK_METRICS else None)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        with np.errstate(divide="ignore", invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN windows
            value = getattr(self, f"_m_{m}")(spec, benchmark)
        value = np.where(np.isfinite(value), value, np.nan)
        self._cache[key] = value
        return value

    def _m_close(self, spec, benchmark):
        return self.close[-1].copy()

    def _m_roc(self, spec, benchmark):
        d = self._days(spec)
        return (self.close[-1] / self.close[-1 - d] - 1) * 100

    def _m_rs(self, spec, benchmark):
        d = self._days(spec)
        bench = self._benchmark(benchmark)
        stock_return = self.close[-1] / self.close[-1 - d] - 1
        bench_return = bench[-1] / bench[-1 - d] - 1
        return ((1 + stock_return) / (1 + bench_return) - 1) * 100

    def _m_mansfield_rs(self, spec, benchmark):
        d = self._days(spec)
        bench = self._benchmark(benchmark)
        rs_line = self.close[-d:] / bench[-d:, None]
        return (rs_line[-1] / rs_line.mean(axis=0) - 1) * 100

    def _ema_last(self, span):
        if not isinstance(span, int) or not 1 <= span <= 500:
            raise ScreenError("EMA period must be a whole number from 1 to 500")
        key = ("ema", span)
        if key not in self._cache:
            self._cache[key] = _ewm_last(self.close, span=span, min_periods=span)
        return self._cache[key]

    def _m_price_vs_ema(self, spec, benchmark):
        right = self._ema_last(spec.get("ema_period"))
        left_ema = spec.get("left_ema")
        left = self.close[-1] if not left_ema else self._ema_last(left_ema)
        return (left / right - 1) * 100

    def _m_avg_volume(self, spec, benchmark):
        d = self._days(spec)
        value = np.nanmean(self.volume[-d:], axis=0)
        return np.where(self._window_complete(d), value, np.nan)

    def _m_avg_turnover(self, spec, benchmark):
        d = self._days(spec)
        value = np.nanmean(self.close[-d:] * self.volume[-d:], axis=0) / 10_000_000
        return np.where(self._window_complete(d), value, np.nan)

    def _m_rvol(self, spec, benchmark):
        d = self._days(spec)
        previous = np.nanmean(self.volume[-1 - d:-1], axis=0)
        value = self.volume[-1] / previous
        return np.where(self.listed[-1 - d], value, np.nan)

    def _m_rsi(self, spec, benchmark):
        period = spec.get("period")
        if not isinstance(period, int) or not 2 <= period <= 100:
            raise ScreenError("rsi: period must be a whole number from 2 to 100")
        timeframe = (spec.get("timeframe") or "D").upper()
        if timeframe == "D":
            closes = self.close
        elif timeframe == "W":
            closes = self.close[self.week_end_positions]
        else:
            raise ScreenError("rsi: timeframe must be D or W")
        return _rsi_last(closes, period)

    def _compare_series(self, series, spec, normalise_by_volume):
        compare = spec.get("compare")
        d = self._days(spec)
        current = series[-1]
        if compare == "ema":
            reference = _ewm_last(series, span=d, min_periods=d)
        elif compare == "ago":
            reference = series[-1 - d]
        elif compare == "high":
            reference = series[-d:].max(axis=0)
        elif compare == "low":
            reference = series[-d:].min(axis=0)
        else:
            raise ScreenError(
                f"{spec['metric']}: compare must be ema, ago, high or low"
            )
        if normalise_by_volume:
            avg_volume = np.nanmean(self.volume[-d:], axis=0)
            return (current - reference) / avg_volume
        return (current / reference - 1) * 100

    def _m_rs_line(self, spec, benchmark):
        bench = self._benchmark(benchmark)
        rs_line = self.close / bench[:, None]
        return self._compare_series(rs_line, spec, normalise_by_volume=False)

    def _m_obv(self, spec, benchmark):
        return self._compare_series(self.obv, spec, normalise_by_volume=True)

    def _m_pvt(self, spec, benchmark):
        return self._compare_series(self.pvt, spec, normalise_by_volume=True)

    def _m_from_high(self, spec, benchmark):
        d = self._days(spec, allow_all=True)
        if d is None:
            reference = self.all_time_high
        else:
            reference = np.where(
                self._window_complete(d), np.nanmax(self.high[-d:], axis=0), np.nan
            )
        return (self.close[-1] / reference - 1) * 100

    def _m_from_low(self, spec, benchmark):
        d = self._days(spec, allow_all=True)
        if d is None:
            reference = self.all_time_low
        else:
            reference = np.where(
                self._window_complete(d), np.nanmin(self.low[-d:], axis=0), np.nan
            )
        return (self.close[-1] / reference - 1) * 100

    # ------------------------------------------------------------------
    # Screening
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_operator(values, op, value):
        if op not in OPERATORS:
            raise ScreenError(f"Unknown operator '{op}'. Use one of: {sorted(OPERATORS)}")
        with np.errstate(invalid="ignore"):
            if op == "above":
                return values > (0 if value is None else value)
            if op == "below":
                return values < (0 if value is None else value)
            if op == "between":
                if not isinstance(value, (list, tuple)) or len(value) != 2:
                    raise ScreenError("between needs two values: [low, high]")
                low, high = sorted(value)
                return (values >= low) & (values <= high)
            if value is None or isinstance(value, (list, tuple)):
                raise ScreenError(f"Operator '{op}' needs one number as value")
            return {
                ">": values > value, ">=": values >= value,
                "<": values < value, "<=": values <= value,
            }[op]

    def screen(self, request):
        """
        request = {
          "universe": "NIFTY 500",
          "benchmark": "NIFTY 500",          # needed for RS metrics
          "filters": [{...metric spec..., "op": ">", "value": 0}, ...],
          "columns": [{...metric spec...}],  # extra columns to show
          "sort": {"by": "<column label>", "descending": true},
          "limit": 100,
          "offset": 0,
          "include_stale": false             # stocks without a bar today
        }
        """
        self.refresh_if_changed()

        universe = request.get("universe")
        if universe not in self.universe_masks:
            raise ScreenError(
                f"Unknown universe '{universe}'. Use one of: {list(self.universe_masks)}"
            )
        benchmark = request.get("benchmark")
        mask = self.universe_masks[universe].copy()
        if not request.get("include_stale"):
            mask &= self.has_latest

        output = {
            "close": self.metric({"metric": "close"}),
            "change_pct": self.metric({"metric": "roc", "unit": "D", "period": 1}),
        }

        for item in request.get("filters") or []:
            spec = {k: v for k, v in item.items() if k not in ("op", "value")}
            if spec.get("metric") in BENCHMARK_METRICS and not benchmark:
                raise ScreenError(f"{spec.get('metric')} needs a benchmark")
            values = self.metric(spec, benchmark)
            mask &= self._apply_operator(values, item.get("op"), item.get("value"))
            output[self.label(spec)] = values

        for spec in request.get("columns") or []:
            if spec.get("metric") in BENCHMARK_METRICS and not benchmark:
                raise ScreenError(f"{spec.get('metric')} needs a benchmark")
            output[self.label(spec)] = self.metric(spec, benchmark)

        idx = np.flatnonzero(mask)

        sort = request.get("sort") or {}
        sort_by = sort.get("by")
        descending = sort.get("descending", True)
        if sort_by and sort_by != "symbol":
            if sort_by not in output:
                raise ScreenError(
                    f"Cannot sort by '{sort_by}'. Available: {['symbol', *output]}"
                )
            keys = output[sort_by][idx]
            keys = np.where(np.isnan(keys), -np.inf if descending else np.inf, keys)
            order = np.argsort(-keys if descending else keys, kind="stable")
            idx = idx[order]
        else:
            idx = idx[np.argsort(self.symbols[idx], kind="stable")]
            if sort_by == "symbol" and descending:
                idx = idx[::-1]

        total = int(len(idx))
        offset = max(0, int(request.get("offset") or 0))
        limit = int(request.get("limit") or total)
        idx = idx[offset: offset + limit]

        rows = []
        for i in idx:
            row = {"symbol": str(self.symbols[i])}
            for name, values in output.items():
                v = values[i]
                row[name] = None if np.isnan(v) else round(float(v), 4)
            rows.append(row)

        return {
            "as_of": str(self.as_of.date()),
            "universe": universe,
            "benchmark": benchmark,
            "total": total,
            "columns": ["symbol", *output],
            "rows": rows,
        }

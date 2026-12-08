from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Each CSV must contain a column named "Symbol".
UNIVERSE_FILES = {
    "NIFTY 50": BASE_DIR / "NIFTY50.csv",
    "NIFTY 100": BASE_DIR / "NIFTY100.csv",
    "NIFTY 200": BASE_DIR / "NIFTY200.csv",
    "NIFTY 500": BASE_DIR / "NIFTY500.csv",
    "NIFTY 750": BASE_DIR / "NIFTY750.csv",
    "ALL STOCKS": BASE_DIR / "NIFTYALL.csv",
}

# These must exactly match the PostgreSQL public table names.
BENCHMARK_TABLES = {
    "NIFTY 50": "NIFTY 50",
    "NIFTY 100": "NIFTY 100",
    "NIFTY 200": "NIFTY 200",
    "NIFTY 500": "NIFTY 500",
    "NIFTY 750": "NIFTY TOTAL MKT",
}

OUTPUT_TABLE = "screener_metrics"
STAGING_TABLE = "screener_metrics_staging"

# Fail before publishing if any CSV constituent has no valid OHLCV table.
STRICT_UNIVERSE_DATA = False
# Stored ROC / RS periods (most used). Any other period is available
# on request through the API (api.py), so it does not need a column.
ROC_PERIODS = {
    "1w": 5,
    "2w": 10,
    "1m": 21,
    "3m": 63,
    "6m": 126,
    "9m": 189,
    "1y": 252,
}

EMA_PERIODS = [10, 20, 50, 100, 200]
VOLUME_AVERAGE_PERIOD = 20
LOOKBACK_52W = 252
ATR_PERIOD = 14

# ---------------------------------------------------------------------------
# Performance settings
# ---------------------------------------------------------------------------
# Stock tables fetched per database round trip.
LOAD_BATCH_SIZE = 200

# Batches downloaded in parallel while the previous batch is calculated.
LOAD_WORKERS = 2

# Keep a local copy of stock history and download only new rows.
# Any change to already-cached rows on the server (split adjustment,
# correction) is detected and that symbol is fully re-downloaded.
# Delete the cache folder at any time to force a full reload.
USE_LOCAL_CACHE = True
CACHE_DIR = BASE_DIR / "cache"

# Compress traffic inside the SSH tunnel (helps on slow connections).
SSH_COMPRESSION = True

# ---------------------------------------------------------------------------
# Output column order
# ---------------------------------------------------------------------------
# Columns of public.screener_metrics appear in this order. Edit freely:
# move lines up or down, or delete a line to drop that column from the
# output. Any calculated column not listed here is added at the end, so
# new indicators are never lost by accident.
DROP_UNLISTED_COLUMNS = False

OUTPUT_COLUMN_ORDER = [
    # Identity
    "date", "symbol", "universe", "benchmark", "rank",

    # Price
    "close", "chg_pct", "volume",

    # Relative strength
    "mansfield_rs", "rs_line", "rs_line_new_high",
    *[f"rs_{label}" for label in ROC_PERIODS],

    # Rate of change
    *[f"roc_{label}" for label in ROC_PERIODS],

    # Trend / moving averages
    "trend_status", "ema_stacked", "ema_200_rising",
    *[
        column
        for period in EMA_PERIODS
        for column in (f"ema_{period}", f"above_ema_{period}")
    ],

    # 52-week range
    "high_52w", "low_52w",
    "pct_from_52w_high", "pct_above_52w_low", "range_position",
    "at_52w_high", "at_52w_low",

    # Volume and liquidity
    "avg_volume_20", "volume_ema_20", "rvol_20",
    "avg_vol_1y", "median_vol_1y", "median_turnover_cr",
    "obv", "pvt",

    # Volatility
    "atr_14", "atr_pct",
]

# ---------------------------------------------------------------------------
# On-demand screener API
# ---------------------------------------------------------------------------
# The daily job saves aligned price data here; api.py loads it.
MARKET_DATA_FILE = BASE_DIR / "market_data.npz"

# Trading sessions kept for on-demand calculations (~6 years).
# Enough for RS/ROC up to 505 days and for EMA/RSI to fully settle.
# All-time high/low always use the complete history.
MARKET_DATA_HISTORY_DAYS = 1500

# Frontend origins allowed to call the API (CORS). Use ["*"] while
# developing; list your real site(s) in production, for example
# ["https://equitycase.in"].
API_ALLOWED_ORIGINS = ["*"]

# Maximum rows returned by one /screen request.
API_MAX_ROWS = 5000

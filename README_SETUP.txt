NSE RS SCREENER BACKEND - SETUP

IMPORTANT
---------
1. Run this project only against your working rs_screener database.
2. Do not change your original equity_ohlc database.
3. Back up public.screener_metrics before the first run if it contains
   results you need to preserve. A successful run replaces that table.
4. Keep your existing .env file private. Never upload passwords or keys.

CSV FILES
---------
Place these six files beside main.py:
    nifty50.csv
    nifty100.csv
    nifty200.csv
    nifty500.csv
    nifty750.csv
    niftyall.csv

Each CSV must contain a column exactly named:
    Symbol

BENCHMARK TABLES
----------------
By default, config.py expects these exact public table names:
    NIFTY 50
    NIFTY 100
    NIFTY 200
    NIFTY 500
    NIFTY 750

Each benchmark table needs:
    date, close

Each stock table needs:
    date, open, high, low, close, volume

The published screener_metrics snapshot includes the latest daily volume,
along with OBV and PVT.

SETUP
-----
1. Copy the Python files into your existing project folder.
2. Keep your existing .env file.
3. Install dependencies:
       pip install -r requirements.txt

4. Confirm .env has DB_NAME=rs_screener.
5. Confirm the CSV files and benchmark table names match your database.
6. Run:
       python main.py

OUTPUT
------
The script creates/replaces:
    public.screener_metrics

One row represents one symbol + universe + benchmark for the latest
benchmark trading date, provided the stock has a bar on that exact date
and enough overlapping history for Mansfield RS.

Ranking is calculated separately within:
    date + universe + benchmark

The highest Mansfield RS receives rank 1.

PERFORMANCE (v4)
----------------
- Table validation is one metadata query instead of one per symbol.
- Stock tables are downloaded 200 at a time with PostgreSQL COPY,
  in background threads while the previous batch is being calculated.
- Only the published date is calculated (same formulas and values as
  before; EMA, OBV, PVT and ATR still use the full history).
- Local cache (folder "cache" beside main.py): after the first run only
  new rows are downloaded. If any older row changes on the server
  (split/bonus adjustment, correction), that symbol is re-downloaded in
  full automatically. Delete the "cache" folder to force a full reload,
  or set USE_LOCAL_CACHE = False in config.py.
- The output table is written with COPY instead of INSERT statements.
- Tuning options are at the bottom of config.py.

NOTES
-----
- Mansfield RS requires 252 overlapping trading observations.
- ROC 1Y requires 252 prior observations.
- Stocks without enough history will not have a valid Mansfield RS and
  will be omitted from that latest ranking group.
- Stock indicators are calculated once per unique symbol.
- Rows from the previous snapshot are reused only as a fallback for
  today's combinations that could not be calculated in this run.
- Relative metrics are calculated separately for each benchmark.
- This version intentionally does not apply hard-coded screener filters.
  Store all calculated metrics so the frontend can let users filter.
- ALL STOCKS is a stock universe loaded from NIFTYALL.csv. It is not
  a benchmark and does not require a NIFTY ALL benchmark history table.
- NIFTY 750 is mapped to the NIFTY TOTAL MKT benchmark table.

ON-DEMAND SCREENER API
----------------------
The frontend sends the filters; the server calculates them for all
stocks and returns the matches (typically 50-400 ms, repeated requests
a few ms).

1. Daily job: python main.py
   Besides publishing screener_metrics it now writes market_data.npz
   (about 125 MB: ~6 years of aligned prices for every stock).

2. Start the API (keep it running):
       uvicorn api:app --host 0.0.0.0 --port 8000
   It reloads market_data.npz automatically after each daily run.
   Interactive docs and a test form: http://<server>:8000/docs

3. Settings in config.py:
       MARKET_DATA_HISTORY_DAYS   sessions kept (default 1500)
       API_ALLOWED_ORIGINS        your frontend's address (CORS)
       API_MAX_ROWS               max rows per request

Endpoints
    GET  /meta     universes, benchmarks, metrics, operators, data date
    POST /screen   run a screen

Request
    {
      "universe": "NIFTY 500",
      "benchmark": "NIFTY 500",
      "filters": [ ...one object per filter row... ],
      "columns": [ ...extra metrics to show, no condition... ],
      "sort": {"by": "mansfield_rs_26w", "descending": true},
      "limit": 100, "offset": 0
    }

Units:     "D" days, "W" weeks (5 sessions), "M" months (21 sessions)
Operators: ">", ">=", "<", "<=", "between" (value: [low, high]),
           "above" / "below" (compared with 0 unless a value is given)

Filter rows (frontend box -> JSON)
  ROC  W/M, Period, Operator, Value
    {"metric":"roc","unit":"W","period":13,"op":">","value":20}
  Price (Close)
    {"metric":"close","op":">","value":100}
  Price (EMA)  Close or EMA vs EMA (result = % difference)
    {"metric":"price_vs_ema","ema_period":50,"op":"above"}
    {"metric":"price_vs_ema","left_ema":50,"ema_period":200,"op":"above"}
  Average Daily Volume
    {"metric":"avg_volume","unit":"D","period":20,"op":">","value":100000}
  Average Turnover (Rs Cr)
    {"metric":"avg_turnover","unit":"D","period":20,"op":">","value":5}
  Relative Volume (today / average of the previous N sessions)
    {"metric":"rvol","unit":"D","period":20,"op":">","value":2}
  Mansfield RS  W/M
    {"metric":"mansfield_rs","unit":"W","period":52,"op":">","value":0}
  RS  D/W/M (D up to 505)
    {"metric":"rs","unit":"D","period":505,"op":">","value":0}
  RSI  D/W candles, Period = RSI length
    {"metric":"rsi","timeframe":"D","period":14,"op":"between","value":[50,70]}
  RS Line  vs its own ema / ago / high / low (result in %)
    {"metric":"rs_line","compare":"high","unit":"W","period":52,"op":">=","value":0}
       (>= 0 means the RS line is at a 52-week high)
  All-time / N-period High and Low (result in %)
    {"metric":"from_high","unit":"ALL","op":">","value":-10}
    {"metric":"from_low","unit":"W","period":52,"op":">","value":30}
  OBV / PVT  vs their own ema / ago / high / low
    {"metric":"obv","compare":"ema","unit":"D","period":20,"op":"above"}
    {"metric":"pvt","compare":"ago","unit":"W","period":4,"op":"above"}
       Result = difference expressed in days of average volume, so it
       can be compared across stocks (OBV +3 = OBV is 3 days' average
       volume above its 20-day EMA).

Each filter's value is returned as a column named like roc_13w,
close_vs_ema50, rsi_14_d, obv_vs_ema_20d (use that name in "sort").

Notes
- Stocks without a bar on the latest session are excluded unless
  "include_stale": true.
- A stock needs enough history for the chosen period; otherwise its
  value is empty and it does not pass the filter.
- Periods count NSE sessions. A day a stock did not trade is treated
  as an unchanged price.

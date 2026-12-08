"""
Fast data loading for the RS screener.

Speed-ups compared with the previous version:
  * One information_schema query validates every stock table
    (previously one inspector call per symbol).
  * No SQLAlchemy table reflection per symbol.
  * Many tables are fetched in one round trip with
    COPY (SELECT ... UNION ALL SELECT ...) TO STDOUT, which is
    much faster than pandas.read_sql over an SSH tunnel.
  * Optional local cache: after the first run only rows newer than the
    cached history are downloaded. A server-side checksum of the
    already-cached rows detects any historical revisions (split /
    bonus adjustments, corrections), in which case the full history is
    downloaded again for that symbol.
"""

import io
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
from psycopg2 import sql

from config import (
    CACHE_DIR,
    LOAD_BATCH_SIZE,
    LOAD_WORKERS,
    UNIVERSE_FILES,
    USE_LOCAL_CACHE,
)

logger = logging.getLogger(__name__)

STOCK_COLUMNS = ["date", "open", "high", "low", "close", "volume"]
STOCK_REQUIRED_COLUMNS = set(STOCK_COLUMNS)
NUMERIC_TYPES = {
    "smallint", "integer", "bigint", "numeric", "real",
    "double precision",
}


# ---------------------------------------------------------------------------
# Universes
# ---------------------------------------------------------------------------

def load_universe_symbols():
    """Read all six CSV files and return {universe_name: [symbols]}."""
    universes = {}

    for universe_name, csv_path in UNIVERSE_FILES.items():
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Missing CSV for {universe_name}: {csv_path}"
            )

        csv_df = pd.read_csv(csv_path)

        if "Symbol" not in csv_df.columns:
            raise ValueError(
                f"{csv_path.name} must contain a 'Symbol' column."
            )

        symbols = (
            csv_df["Symbol"]
            .dropna()
            .astype(str)
            .str.strip()
            .str.upper()
        )
        symbols = symbols[symbols.ne("")]
        symbols = symbols.drop_duplicates().tolist()

        if not symbols:
            raise ValueError(f"No symbols found in {csv_path.name}")

        universes[universe_name] = symbols

        print(
            f"{universe_name}: {len(symbols)} symbols "
            f"({csv_path.name})"
        )

    return universes


# ---------------------------------------------------------------------------
# Table validation (one query)
# ---------------------------------------------------------------------------

def get_table_columns(engine):
    """Return {table_name: {column_name: data_type}} for schema public."""
    query = """
        SELECT table_name, column_name, data_type
        FROM information_schema.columns
        WHERE table_schema = 'public'
    """
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
    finally:
        raw.close()

    tables = {}
    for table_name, column_name, data_type in rows:
        tables.setdefault(table_name, {})[column_name] = data_type
    return tables


def get_stock_table_status(engine, symbols, table_columns=None):
    """Return (available, missing, date_types) using one metadata query."""
    if table_columns is None:
        table_columns = get_table_columns(engine)

    available, missing = [], []
    date_types = {}

    for symbol in sorted(set(symbols)):
        columns = table_columns.get(symbol)
        if columns is None or not STOCK_REQUIRED_COLUMNS.issubset(columns):
            missing.append(symbol)
            continue
        available.append(symbol)
        date_types[symbol] = columns["date"]

    return available, missing, date_types


# ---------------------------------------------------------------------------
# Low-level batched COPY
# ---------------------------------------------------------------------------

def _copy_to_frame(engine, query, dtype=None):
    """Run COPY (query) TO STDOUT CSV and parse it with pandas."""
    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            buffer = io.StringIO()
            copy_sql = sql.SQL(
                "COPY ({}) TO STDOUT WITH (FORMAT csv, HEADER true)"
            ).format(query)
            cur.copy_expert(copy_sql.as_string(cur), buffer)
        raw.commit()
    finally:
        raw.close()

    buffer.seek(0)
    return pd.read_csv(
        buffer,
        dtype=dtype or {"symbol": str},
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",  # exact same floats as the server
    )


def _select_for(symbol, columns, after_date=None):
    parts = [sql.SQL("SELECT {} AS symbol").format(sql.Literal(symbol))]
    parts += [sql.Identifier(column) for column in columns]
    query = sql.SQL("{} FROM {}").format(
        sql.SQL(", ").join(parts),
        sql.Identifier("public", symbol),
    )
    if after_date is not None:
        query = sql.SQL("{} WHERE {} > {}").format(
            query, sql.Identifier("date"), sql.Literal(after_date)
        )
    return query


def _fetch_tables(engine, requests, columns):
    """
    requests: list of (table_name, after_date_or_None).
    Returns a long DataFrame with a 'symbol' column. Falls back to one
    query per table if the combined query fails (e.g. one bad table).
    """
    if not requests:
        return pd.DataFrame(columns=["symbol", *columns])

    union = sql.SQL(" UNION ALL ").join(
        _select_for(name, columns, after) for name, after in requests
    )
    try:
        return _copy_to_frame(engine, union)
    except Exception:
        if len(requests) == 1:
            raise
        logger.warning(
            "Batch query failed; retrying %s tables one by one.",
            len(requests),
        )

    frames = []
    for name, after in requests:
        try:
            frames.append(_copy_to_frame(engine, _select_for(name, columns, after)))
        except Exception as exc:
            logger.error("Failed loading public.%s: %s", name, exc)
    if not frames:
        return pd.DataFrame(columns=["symbol", *columns])
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# Cleaning (same rules as before)
# ---------------------------------------------------------------------------

def _clean(df, columns, label):
    """Same cleaning as the previous _load_table_columns."""
    df = df[columns].copy()
    df["date"] = pd.to_datetime(
        df["date"], errors="coerce", format="ISO8601"
    ).dt.normalize()
    df = df.dropna(subset=["date"])

    for column in columns:
        if column != "date":
            df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)

    df = df.set_index("date").sort_index(kind="mergesort")
    df = df[~df.index.duplicated(keep="last")]
    return df


def _clean_stock(df, symbol):
    df = _clean(df, STOCK_COLUMNS, symbol)
    df = df.dropna(subset=["open", "high", "low", "close"])
    return df


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------

def load_benchmarks(engine, benchmark_tables):
    """Load all benchmark tables in one round trip. Returns {name: df}."""
    long = _fetch_tables(
        engine,
        [(table, None) for table in benchmark_tables.values()],
        ["date", "close"],
    )
    groups = dict(tuple(long.groupby("symbol", sort=False)))

    result = {}
    for name, table in benchmark_tables.items():
        if table not in groups:
            raise ValueError(f"No data found in public.{table}")
        df = _clean(groups[table], ["date", "close"], table)
        df = df.dropna(subset=["close"])
        df = df[df["close"] > 0]
        if df.empty:
            raise ValueError(
                f"No valid closing prices in benchmark table {table}"
            )
        result[name] = df[["close"]]
    return result


# ---------------------------------------------------------------------------
# Local cache
# ---------------------------------------------------------------------------

class StockCache:
    """
    One .npz file per symbol + a JSON manifest holding, per symbol,
    the server-side fingerprint of the rows that are cached.
    """

    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.dir / "manifest.json"
        try:
            self.manifest = json.loads(self.manifest_path.read_text())
        except Exception:
            self.manifest = {}
        self._dirty = False

    def _path(self, symbol):
        return self.dir / f"{quote(symbol, safe='')}.npz"

    def get(self, symbol):
        meta = self.manifest.get(symbol)
        path = self._path(symbol)
        if meta is None or not path.exists():
            return None, None
        try:
            with np.load(path, allow_pickle=False) as data:
                index = pd.DatetimeIndex(
                    data["date"].astype("datetime64[ns]"), name="date"
                )
                df = pd.DataFrame(
                    {c: data[c] for c in STOCK_COLUMNS[1:]}, index=index
                )
            return meta, df
        except Exception:
            return None, None

    def put(self, symbol, df, fingerprint):
        path = self._path(symbol)
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(
            tmp,
            date=df.index.values.astype("datetime64[ns]").view("int64"),
            **{c: df[c].to_numpy(dtype=float) for c in STOCK_COLUMNS[1:]},
        )
        os.replace(tmp, path)
        self.manifest[symbol] = fingerprint
        self._dirty = True

    def touch(self, symbol, fingerprint):
        if self.manifest.get(symbol) != fingerprint:
            self.manifest[symbol] = fingerprint
            self._dirty = True

    def save(self):
        if self._dirty:
            tmp = self.manifest_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.manifest))
            os.replace(tmp, self.manifest_path)
            self._dirty = False


def _fingerprint_query(symbol, cached_max):
    """
    Cheap checksum (row count + float sums of prices and volume) of the
    rows up to cached_max and of all rows. Any revision of cached rows
    (split adjustment, correction, deletion) changes the checksum and
    forces a full re-download of that symbol. Sums are exact for
    unchanged data; a physical reorder of the table can at worst cause
    an unnecessary full re-download, never stale data.
    """
    date = sql.Identifier("date")
    upto = (
        sql.SQL("{} <= {}").format(date, sql.Literal(cached_max))
        if cached_max is not None else sql.SQL("false")
    )
    price = sql.SQL(
        "(coalesce(open::float8,0) + coalesce(high::float8,0) + "
        "coalesce(low::float8,0) + coalesce(close::float8,0))"
    )
    vol = sql.SQL("coalesce(volume::float8,0)")
    checksum = sql.SQL(
        "sum({p}) FILTER (WHERE {f})::text || '|' || "
        "sum({v}) FILTER (WHERE {f})::text"
    )
    return sql.SQL(
        "SELECT {sym} AS symbol, "
        "count(*) FILTER (WHERE {upto}) AS n_old, {ck_old} AS s_old, "
        "count(*) AS n_all, {ck_all} AS s_all, "
        "max({date})::text AS max_date FROM {tbl}"
    ).format(
        sym=sql.Literal(symbol),
        upto=upto,
        ck_old=checksum.format(p=price, v=vol, f=upto),
        ck_all=checksum.format(p=price, v=vol, f=sql.SQL("true")),
        date=date,
        tbl=sql.Identifier("public", symbol),
    )


def _same_sum(a, b):
    empty = (None, "")
    if a in empty or b in empty:
        return a in empty and b in empty
    return str(a) == str(b)


# ---------------------------------------------------------------------------
# Batched stock loading
# ---------------------------------------------------------------------------

def _load_batch_plain(engine, symbols):
    long = _fetch_tables(engine, [(s, None) for s in symbols], STOCK_COLUMNS)
    out = {}
    for symbol, group in long.groupby("symbol", sort=False):
        df = _clean_stock(group, symbol)
        if not df.empty:
            out[symbol] = df
    return out, {"full": len(out), "incremental": 0}


def _load_batch_cached(engine, symbols, cache, date_types):
    # 1. Fingerprints for every table in the batch (one round trip).
    cached = {}
    fp_queries = []
    for symbol in symbols:
        meta, df = (None, None)
        if date_types.get(symbol) == "date":
            meta, df = cache.get(symbol)
        cached[symbol] = (meta, df)
        fp_queries.append(
            _fingerprint_query(symbol, meta["max_date"] if meta else None)
        )

    try:
        fps = _copy_to_frame(
            engine, sql.SQL(" UNION ALL ").join(fp_queries), dtype=str
        )
        fps = {
            row["symbol"]: row
            for row in fps.astype(object).where(fps.notna(), None).to_dict("records")
        }
    except Exception:
        logger.warning("Fingerprint query failed; loading batch without cache.")
        return _load_batch_plain(engine, symbols)

    # 2. Decide what to download.
    requests = []
    plan = {}
    for symbol in symbols:
        meta, df = cached[symbol]
        fp = fps.get(symbol)
        if fp is None:
            continue
        new_fp = {
            "max_date": fp["max_date"],
            "n": int(fp["n_all"]),
            "s": fp["s_all"],
        }
        reusable = (
            meta is not None
            and df is not None
            and int(fp["n_old"]) == meta["n"]
            and _same_sum(fp["s_old"], meta["s"])
        )
        if reusable:
            if int(fp["n_all"]) == meta["n"]:
                plan[symbol] = ("cached", new_fp)
            else:
                plan[symbol] = ("incremental", new_fp)
                requests.append((symbol, meta["max_date"]))
        else:
            plan[symbol] = ("full", new_fp)
            requests.append((symbol, None))

    # 3. Download new / changed rows in one round trip.
    long = _fetch_tables(engine, requests, STOCK_COLUMNS)
    groups = dict(tuple(long.groupby("symbol", sort=False)))

    out = {}
    counts = {"full": 0, "incremental": 0}
    for symbol, (mode, new_fp) in plan.items():
        try:
            if mode == "cached":
                df = cached[symbol][1]
                cache.touch(symbol, new_fp)
            elif mode == "incremental":
                new_rows = groups.get(symbol)
                df = cached[symbol][1]
                if new_rows is not None:
                    df = pd.concat([df, _clean_stock(new_rows, symbol)])
                    df = df[~df.index.duplicated(keep="last")]
                cache.put(symbol, df, new_fp)
                counts["incremental"] += 1
            else:
                group = groups.get(symbol)
                if group is None:
                    continue
                df = _clean_stock(group, symbol)
                if df.empty:
                    continue
                if date_types.get(symbol) == "date":
                    cache.put(symbol, df, new_fp)
                counts["full"] += 1
        except Exception:
            logger.exception("Failed preparing data for %s", symbol)
            continue
        if not df.empty:
            out[symbol] = df

    return out, counts


def iter_stock_batches(engine, symbols, date_types=None):
    """
    Yield {symbol: cleaned OHLCV DataFrame} batch by batch. The next
    batches are downloaded in background threads while the caller
    computes the current one.
    """
    date_types = date_types or {}
    cache = StockCache(CACHE_DIR) if USE_LOCAL_CACHE else None
    batches = [
        symbols[i: i + LOAD_BATCH_SIZE]
        for i in range(0, len(symbols), LOAD_BATCH_SIZE)
    ]

    def work(batch):
        if cache is not None:
            return _load_batch_cached(engine, batch, cache, date_types)
        return _load_batch_plain(engine, batch)

    totals = {"full": 0, "incremental": 0}
    with ThreadPoolExecutor(max_workers=max(1, LOAD_WORKERS)) as pool:
        futures = [pool.submit(work, batch) for batch in batches[: LOAD_WORKERS + 1]]
        next_index = len(futures)
        for number in range(len(batches)):
            data, counts = futures[number].result()
            futures[number] = None  # free memory
            if next_index < len(batches):
                futures.append(pool.submit(work, batches[next_index]))
                next_index += 1
            for key in totals:
                totals[key] += counts[key]
            logger.info(
                "Loaded batch %s/%s (%s symbols)",
                number + 1, len(batches), len(data),
            )
            yield data

    if cache is not None:
        cache.save()
    logger.info(
        "Stock history: %s full downloads, %s incremental updates, "
        "rest served from local cache.",
        totals["full"], totals["incremental"],
    )


# ---------------------------------------------------------------------------
# Single-table helpers (kept for compatibility with other scripts)
# ---------------------------------------------------------------------------

def load_stock_data(engine, symbol):
    """Load and clean one stock's daily OHLCV history."""
    long = _fetch_tables(engine, [(symbol, None)], STOCK_COLUMNS)
    df = _clean_stock(long, symbol)
    if df.empty:
        raise ValueError(f"No valid OHLC data for {symbol}")
    return df


def load_benchmark_data(engine, table_name):
    """Benchmark tables need only date and close."""
    return load_benchmarks(engine, {table_name: table_name})[table_name]

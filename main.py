import logging
import time

import pandas as pd

from config import (
    BENCHMARK_TABLES,
    MARKET_DATA_FILE,
    MARKET_DATA_HISTORY_DAYS,
    DROP_UNLISTED_COLUMNS,
    OUTPUT_COLUMN_ORDER,
    STRICT_UNIVERSE_DATA,
)
from database import close_connection, get_engine
from data_loader import (
    get_stock_table_status,
    iter_stock_batches,
    load_benchmarks,
    load_universe_symbols,
)
from indicators import (
    calculate_relative_snapshot,
    calculate_stock_snapshot,
    prepare_benchmark_arrays,
    prepare_stock_arrays,
)
from market_data import MarketDataBuilder
from publisher import (
    load_existing_snapshot,
    publish_latest_snapshot,
)
from ranking import calculate_ranking


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

VOLUME_COLUMNS = ("volume", "obv", "pvt")


def _has_volume_indicators(row):
    return all(pd.notna(row.get(column)) for column in VOLUME_COLUMNS)


def calculate_symbol_rows(
    symbol, stock_data, symbol_combinations, benchmark_arrays, benchmark_dates
):
    """Return {(symbol, universe, benchmark): row} for one stock."""
    arrays = prepare_stock_arrays(stock_data)

    needed_dates = {
        benchmark_dates[benchmark_name]
        for _, benchmark_name in symbol_combinations
    }
    base_rows = calculate_stock_snapshot(arrays, needed_dates)
    if not base_rows:
        return {}

    relative_cache = {}
    rows = {}

    for universe_name, benchmark_name in symbol_combinations:
        as_of_date = benchmark_dates[benchmark_name]
        base_row = base_rows.get(as_of_date)
        if base_row is None:
            continue

        if benchmark_name not in relative_cache:
            relative_cache[benchmark_name] = calculate_relative_snapshot(
                arrays, benchmark_arrays[benchmark_name], as_of_date
            )
        relative_row = relative_cache[benchmark_name]

        if relative_row is None or pd.isna(relative_row.get("mansfield_rs")):
            continue

        row = dict(base_row)
        row.update(relative_row)

        if not _has_volume_indicators(row):
            logger.warning(
                "%s | %s | %s: Volume/OBV/PVT is NULL.",
                symbol, universe_name, benchmark_name,
            )
            continue

        row["date"] = as_of_date.date()
        row["symbol"] = symbol
        row["universe"] = universe_name
        row["benchmark"] = benchmark_name
        rows[(symbol, universe_name, benchmark_name)] = row

    return rows


def order_columns(snapshot):
    """Arrange columns as listed in config.OUTPUT_COLUMN_ORDER."""
    listed = [c for c in OUTPUT_COLUMN_ORDER if c in snapshot.columns]
    unlisted = [c for c in snapshot.columns if c not in set(listed)]

    if DROP_UNLISTED_COLUMNS:
        protected = {"date", "symbol", "universe", "benchmark", "rank", *VOLUME_COLUMNS}
        unlisted = [c for c in unlisted if c in protected]

    return snapshot[listed + unlisted]


def main():
    engine = None
    started = time.perf_counter()

    try:
        engine = get_engine()
        logger.info("Connected to working PostgreSQL database.")

        # 1. Load universes.
        universes = load_universe_symbols()

        all_symbols = sorted({
            symbol
            for symbols in universes.values()
            for symbol in symbols
        })

        logger.info(
            "Loaded %s universes and %s unique symbols.",
            len(universes),
            len(all_symbols),
        )

        # 2. Validate stock tables (single metadata query).
        available_symbols, missing_symbols, date_types = (
            get_stock_table_status(engine, all_symbols)
        )

        logger.info(
            "Available stock tables: %s | Missing: %s",
            len(available_symbols),
            len(missing_symbols),
        )

        if missing_symbols:
            logger.warning(
                "Skipping missing stock tables: %s",
                ", ".join(missing_symbols),
            )

            if STRICT_UNIVERSE_DATA:
                raise RuntimeError("Missing or invalid stock tables.")

        # 3. Load benchmarks (single round trip).
        logger.info("Loading %s benchmarks", len(BENCHMARK_TABLES))
        benchmark_data = load_benchmarks(engine, BENCHMARK_TABLES)

        if not benchmark_data:
            raise RuntimeError("No benchmark data available.")

        benchmark_dates = {
            name: pd.Timestamp(df.index.max())
            for name, df in benchmark_data.items()
        }
        benchmark_arrays = {
            name: prepare_benchmark_arrays(df["close"])
            for name, df in benchmark_data.items()
        }

        # Aligned price arrays for the on-demand API (api.py).
        market_builder = MarketDataBuilder(
            benchmark_data, MARKET_DATA_HISTORY_DAYS
        )

        # 4. Combinations per symbol.
        available_set = set(available_symbols)
        combinations = {}

        for universe_name, symbols in universes.items():
            for benchmark_name in benchmark_data:
                for symbol in symbols:
                    if symbol in available_set:
                        combinations.setdefault(symbol, []).append(
                            (universe_name, benchmark_name)
                        )

        # 5. Load stock history in batches and calculate.
        calculated_rows = {}
        calculated_count = 0
        failed = []

        for batch in iter_stock_batches(
            engine, available_symbols, date_types
        ):
            for symbol, stock_data in batch.items():
                try:
                    market_builder.add(symbol, stock_data)
                except Exception:
                    logger.exception(
                        "Market data skipped for %s", symbol
                    )
                try:
                    rows = calculate_symbol_rows(
                        symbol,
                        stock_data,
                        combinations.get(symbol, []),
                        benchmark_arrays,
                        benchmark_dates,
                    )
                    calculated_rows.update(rows)
                    calculated_count += 1
                except Exception:
                    failed.append(symbol)
                    logger.exception(
                        "Failed processing stock: %s", symbol
                    )

        logger.info(
            "Calculated %s stocks in %.1fs so far.",
            calculated_count,
            time.perf_counter() - started,
        )

        try:
            market_builder.save(MARKET_DATA_FILE)
        except Exception:
            logger.exception("Could not save market data for the API.")

        # 6. Fallback: today's previously published rows for any
        #    combination that could not be calculated in this run.
        current_dates = sorted({d.date() for d in benchmark_dates.values()})
        existing = load_existing_snapshot(engine, current_dates)
        existing_lookup = {}

        if not existing.empty:
            required_columns = {"symbol", "universe", "benchmark", "date"}
            if not required_columns.issubset(existing.columns):
                raise RuntimeError(
                    "Existing screener_metrics table is missing "
                    "required columns."
                )
            existing = existing.drop(columns=["rank"], errors="ignore")
            existing["date"] = pd.to_datetime(existing["date"]).dt.date
            for row in existing.to_dict("records"):
                key = (
                    row["symbol"], row["universe"],
                    row["benchmark"], row["date"],
                )
                existing_lookup[key] = row

        final_rows = []
        reused_count = 0

        for symbol, symbol_combinations in combinations.items():
            for universe_name, benchmark_name in symbol_combinations:
                calculated_key = (symbol, universe_name, benchmark_name)

                if calculated_key in calculated_rows:
                    final_rows.append(calculated_rows[calculated_key])
                    continue

                as_of_date = benchmark_dates[benchmark_name].date()
                existing_row = existing_lookup.get(
                    (symbol, universe_name, benchmark_name, as_of_date)
                )
                if existing_row is not None and _has_volume_indicators(
                    existing_row
                ):
                    final_rows.append(existing_row)
                    reused_count += 1

        if not final_rows:
            raise RuntimeError(
                "No rows available to publish. Check stock dates, "
                "benchmark dates, Mansfield RS, OBV and PVT values."
            )

        # 7. Rank complete snapshot.
        snapshot = pd.DataFrame(final_rows)
        snapshot = calculate_ranking(snapshot)
        snapshot = order_columns(snapshot)
        snapshot["date"] = pd.to_datetime(snapshot["date"]).dt.date

        for column in VOLUME_COLUMNS:
            if column not in snapshot.columns:
                raise RuntimeError(f"Cannot publish: {column} is missing.")
            if snapshot[column].isna().any():
                raise RuntimeError(
                    f"Cannot publish: {column} contains NULL values."
                )

        # 8. Publish.
        publish_latest_snapshot(engine, snapshot)

        logger.info("=" * 60)
        logger.info("CALCULATION COMPLETED")
        logger.info("Stocks checked: %s", len(available_symbols))
        logger.info("Stocks calculated: %s", calculated_count)
        logger.info("Rows reused from previous snapshot: %s", reused_count)
        logger.info("Published rows: %s", len(snapshot))
        logger.info("Total time: %.1fs", time.perf_counter() - started)
        logger.info("Output: public.screener_metrics")
        logger.info("=" * 60)

    finally:
        if engine is not None:
            close_connection()


if __name__ == "__main__":
    main()

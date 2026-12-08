import io

import pandas as pd
from sqlalchemy import inspect, text

from config import OUTPUT_TABLE, STAGING_TABLE


def load_existing_snapshot(engine, dates=None):
    """
    Load previously published metrics (only for the given dates, if any).
    Returns an empty DataFrame if the table does not exist yet.
    """
    if not inspect(engine).has_table(OUTPUT_TABLE, schema="public"):
        return pd.DataFrame()

    query = f'SELECT * FROM public."{OUTPUT_TABLE}"'
    params = {}
    if dates:
        query += " WHERE date = ANY(:dates)"
        params["dates"] = list(dates)

    try:
        with engine.connect() as connection:
            return pd.read_sql(text(query), connection, params=params)
    except Exception:
        return pd.DataFrame()


def publish_latest_snapshot(engine, snapshot: pd.DataFrame):
    """
    Publish the complete screener snapshot through a staging table.
    The staging table is filled with PostgreSQL COPY (much faster than
    multi-row INSERT statements) and swapped in within one transaction.
    """

    if snapshot.empty:
        raise ValueError(
            "Snapshot is empty; refusing to replace output table."
        )

    snapshot = snapshot.copy()

    required_indicators = ["volume", "obv", "pvt"]

    missing_columns = [
        column
        for column in required_indicators
        if column not in snapshot.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}. "
            "Check indicators.py and main.py."
        )

    if snapshot[required_indicators].isna().any().any():
        raise ValueError(
            "Volume, OBV or PVT contains NULL values. "
            "Refusing to publish incomplete metrics."
        )

    staging = STAGING_TABLE
    final = OUTPUT_TABLE

    # Same column types pandas.to_sql would have created.
    create_sql = pd.io.sql.get_schema(snapshot, staging, con=engine)
    create_sql = create_sql.replace(
        f'CREATE TABLE "{staging}"',
        f'CREATE TABLE public."{staging}"',
        1,
    )

    buffer = io.StringIO()
    snapshot.to_csv(buffer, index=False, header=False, na_rep="")
    buffer.seek(0)
    columns = ", ".join(f'"{column}"' for column in snapshot.columns)

    raw = engine.raw_connection()
    try:
        with raw.cursor() as cur:
            cur.execute(f'DROP TABLE IF EXISTS public."{staging}"')
            cur.execute(create_sql)
            cur.copy_expert(
                f'COPY public."{staging}" ({columns}) '
                "FROM STDIN WITH (FORMAT csv, NULL '')",
                buffer,
            )

            # Replace final table atomically (same transaction).
            cur.execute(f'DROP TABLE IF EXISTS public."{final}"')
            cur.execute(
                f'ALTER TABLE public."{staging}" RENAME TO "{final}"'
            )
            cur.execute(
                f'CREATE INDEX "idx_{final}_lookup" '
                f'ON public."{final}" (date, universe, benchmark, rank)'
            )
            cur.execute(
                f'CREATE INDEX "idx_{final}_symbol" '
                f'ON public."{final}" (symbol)'
            )
        raw.commit()
    except Exception:
        raw.rollback()
        raise
    finally:
        raw.close()

    print(
        f"Successfully published {len(snapshot)} rows "
        f"with Volume, OBV and PVT."
    )

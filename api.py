"""
On-demand screener API.

Run (after the daily job has created market_data.npz):
    uvicorn api:app --host 0.0.0.0 --port 8000

Endpoints
    GET  /health   quick status
    GET  /meta     universes, benchmarks, metrics, operators, data date
    POST /screen   run a screen (see README_SETUP.txt for examples)

Interactive docs: http://<server>:8000/docs
"""

from typing import List, Literal, Optional, Union

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from config import API_ALLOWED_ORIGINS, API_MAX_ROWS, MARKET_DATA_FILE
from data_loader import load_universe_symbols
from screener_engine import METRIC_INFO, ScreenError, ScreenerEngine

Metric = Literal[tuple(METRIC_INFO)]


class MetricSpec(BaseModel):
    metric: Metric
    unit: Optional[Literal["D", "W", "M", "ALL"]] = Field(
        None, description="D = days, W = weeks, M = months, ALL = all-time (from_high / from_low)"
    )
    period: Optional[int] = Field(None, ge=1)
    timeframe: Optional[Literal["D", "W"]] = Field(None, description="RSI candles")
    ema_period: Optional[int] = Field(None, ge=1, le=500, description="price_vs_ema: EMA on the right side")
    left_ema: Optional[int] = Field(None, ge=1, le=500, description="price_vs_ema: EMA on the left side; empty = Close")
    compare: Optional[Literal["ema", "ago", "high", "low"]] = Field(
        None, description="rs_line / obv / pvt: compare with its own EMA, value N ago, N high or N low"
    )


class Filter(MetricSpec):
    op: Literal[">", ">=", "<", "<=", "between", "above", "below"]
    value: Optional[Union[float, List[float]]] = None


class Sort(BaseModel):
    by: str = "symbol"
    descending: bool = True


class ScreenRequest(BaseModel):
    universe: str
    benchmark: Optional[str] = None
    filters: List[Filter] = []
    columns: List[MetricSpec] = []
    sort: Optional[Sort] = None
    limit: int = Field(100, ge=1, le=API_MAX_ROWS)
    offset: int = Field(0, ge=0)
    include_stale: bool = False


def _clean(model):
    return {k: v for k, v in model.model_dump().items() if v is not None}


app = FastAPI(title="RS Screener API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=API_ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

engine = ScreenerEngine(MARKET_DATA_FILE, load_universe_symbols())


@app.get("/health")
def health():
    engine.refresh_if_changed()
    return {"status": "ok", "as_of": str(engine.as_of.date())}


@app.get("/meta")
def meta():
    engine.refresh_if_changed()
    return engine.meta()


@app.post("/screen")
def screen(request: ScreenRequest):
    payload = {
        "universe": request.universe,
        "benchmark": request.benchmark,
        "filters": [_clean(f) for f in request.filters],
        "columns": [_clean(c) for c in request.columns],
        "sort": request.sort.model_dump() if request.sort else None,
        "limit": request.limit,
        "offset": request.offset,
        "include_stale": request.include_stale,
    }
    try:
        return engine.screen(payload)
    except ScreenError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

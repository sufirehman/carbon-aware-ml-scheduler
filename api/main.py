"""FastAPI app. Run locally with: uvicorn api.main:app --reload"""
from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

import camltc

from . import db
from .routers import grid, hardware, plan, prices
from .schemas import Health

app = FastAPI(
    title="CAML-TC API",
    version=camltc.__version__,
    description="Carbon-aware planning for ML compute. Signal: average carbon intensity (NESO), not marginal.",
)

# The live web app and local dev. CORS_ORIGINS (comma-separated) replaces this list.
DEFAULT_CORS_ORIGINS = "https://carbon-aware-ml-scheduler.vercel.app,http://localhost:3000"
_origins = os.environ.get("CORS_ORIGINS") or DEFAULT_CORS_ORIGINS
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

app.include_router(grid.router)
app.include_router(prices.router)
app.include_router(hardware.router)
app.include_router(plan.router)


def check_database() -> str:
    if db.database_url() is None:
        return "not_configured"
    try:
        with db.get_engine().connect() as conn:
            conn.execute(text("SELECT 1"))
        return "ok"
    except Exception:
        return "unavailable"


@app.get("/health", response_model=Health, tags=["meta"])
def health() -> dict:
    """Liveness plus a database check. The API still serves /grid and /plan without a database."""
    return {"status": "ok", "version": camltc.__version__, "database": check_database()}

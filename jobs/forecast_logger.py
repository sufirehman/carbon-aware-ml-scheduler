"""Every 30 minutes: fetch the live NESO fw48h forecast and log it to Postgres (forecast_log).

    python -m jobs.forecast_logger      # needs DATABASE_URL (env or .env)

The web app reads the latest logged forecast through GET /api/snapshot.
Only live data is logged. If NESO is down the run fails and nothing is written:
logging the bundled fallback would poison the forecast-error history.
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional

import pandas as pd
from sqlalchemy.engine import Engine

from camltc.providers import NESOProvider

log = logging.getLogger("forecast_logger")


def forecast_rows(df: pd.DataFrame, fetched_at: pd.Timestamp, region: str = "national") -> list[dict]:
    rows = []
    for _, r in df.iterrows():
        lead = max(0, int((r["from"] - fetched_at).total_seconds() // 60))
        rows.append({
            "provider": "neso",
            "region": region,
            "fetched_at": fetched_at.to_pydatetime(),
            "slot_from": r["from"].to_pydatetime(),
            "slot_to": r["to"].to_pydatetime(),
            "lead_minutes": lead,
            "forecast": None if pd.isna(r["forecast"]) else float(r["forecast"]),
            "actual": None if pd.isna(r["actual"]) else float(r["actual"]),
            "intensity_index": r["index"] if isinstance(r["index"], str) else None,
        })
    return rows


def log_forecast(engine: Engine, rows: list[dict]) -> int:
    """Insert rows; a re-run for the same fetch time is a no-op. Returns rows inserted."""
    from api.models import ForecastLog

    if not rows:
        return 0
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    stmt = insert(ForecastLog).values(rows).on_conflict_do_nothing(
        index_elements=["region", "fetched_at", "slot_from"])
    with engine.begin() as conn:
        result = conn.execute(stmt)
    return result.rowcount or 0


def run(now: Optional[pd.Timestamp] = None, provider: Optional[NESOProvider] = None,
        engine: Optional[Engine] = None) -> dict:
    from api import db

    if engine is None and db.database_url() is None:
        raise SystemExit("DATABASE_URL is not set (put it in .env locally, or in the environment)")
    now = (pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)).floor("min")
    provider = provider or NESOProvider()
    df = provider.fetch_live(now)  # raises on failure: never log fallback data
    inserted = log_forecast(engine or db.get_engine(), forecast_rows(df, now))
    log.info("logged %s of %d forecast slots", inserted, len(df))
    return {"slots": len(df), "inserted": inserted}


def main(argv: Optional[list[str]] = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

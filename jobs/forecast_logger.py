"""Every 30 minutes: log the live NESO fw48h forecast (forecast_log) and generation mix (generation_mix).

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


def mix_rows(mix: dict, fetched_at: pd.Timestamp, region: str = "national") -> list[dict]:
    return [
        {"provider": "neso", "region": region, "fetched_at": fetched_at.to_pydatetime(),
         "fuel": str(fuel), "percent": float(pct)}
        for fuel, pct in mix.items()
    ]


def _insert_ignore(engine: Engine, model, rows: list[dict], keys: list[str]) -> int:
    """Insert rows; a re-run for the same fetch time is a no-op. Returns rows inserted."""
    if not rows:
        return 0
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    # RETURNING gives a true count; psycopg reports rowcount -1 for this statement.
    stmt = insert(model).values(rows).on_conflict_do_nothing(index_elements=keys).returning(model.id)
    with engine.begin() as conn:
        return len(conn.execute(stmt).fetchall())


def log_forecast(engine: Engine, rows: list[dict]) -> int:
    from api.models import ForecastLog

    return _insert_ignore(engine, ForecastLog, rows, ["region", "fetched_at", "slot_from"])


def log_generation_mix(engine: Engine, rows: list[dict]) -> int:
    from api.models import GenerationMix

    return _insert_ignore(engine, GenerationMix, rows, ["region", "fetched_at", "fuel"])


def run(now: Optional[pd.Timestamp] = None, provider: Optional[NESOProvider] = None,
        engine: Optional[Engine] = None) -> dict:
    from api import db

    if engine is None and db.database_url() is None:
        raise SystemExit("DATABASE_URL is not set (put it in .env locally, or in the environment)")
    now = (pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)).floor("min")
    provider = provider or NESOProvider()
    df = provider.fetch_live(now)  # raises on failure: never log fallback data
    engine = engine or db.get_engine()
    inserted = log_forecast(engine, forecast_rows(df, now))
    log.info("logged %s of %d forecast slots", inserted, len(df))

    # The mix is secondary: if NESO's /generation fails, the forecast is still logged.
    mix = provider.get_generation_mix()
    mix_inserted = log_generation_mix(engine, mix_rows(mix, now)) if mix else 0
    if not mix:
        log.warning("generation mix unavailable this run")
    else:
        log.info("logged %s generation-mix rows", mix_inserted)
    return {"slots": len(df), "inserted": inserted, "mix_inserted": mix_inserted}


def main(argv: Optional[list[str]] = None) -> int:
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run()
    return 0


if __name__ == "__main__":
    sys.exit(main())

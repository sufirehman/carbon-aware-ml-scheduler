"""Every 30 minutes: fetch the live NESO fw48h forecast, log it to Postgres, write the snapshot.

    python -m jobs.forecast_logger                 # DB if DATABASE_URL is set, plus snapshot
    python -m jobs.forecast_logger --require-db    # fail if the DB is not configured (CI)
    python -m jobs.forecast_logger --no-db         # snapshot only

Only live data is logged. If NESO is down the run fails and the previous snapshot is
left in place: logging the bundled fallback would poison the forecast-error history.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from sqlalchemy.engine import Engine

from camltc.providers import NESOProvider

from .snapshot import DEFAULT_PATH, build_snapshot, write_snapshot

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


def run(snapshot_path: Path = DEFAULT_PATH, use_db: Optional[bool] = None,
        now: Optional[pd.Timestamp] = None, provider: Optional[NESOProvider] = None,
        engine: Optional[Engine] = None) -> dict:
    """use_db: True = required, False = skip, None = use it if DATABASE_URL is set."""
    from api import db

    now = (pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)).floor("min")
    provider = provider or NESOProvider()
    df = provider.fetch_live(now)  # raises on failure: never log or publish fallback data
    mix = provider.get_generation_mix()

    inserted = None
    if use_db is not False:
        if engine is None and db.database_url() is None:
            if use_db:
                raise SystemExit("DATABASE_URL is not set but --require-db was given")
            log.warning("DATABASE_URL not set: skipping the forecast log")
        else:
            inserted = log_forecast(engine or db.get_engine(), forecast_rows(df, now))
            log.info("logged %s forecast slots", inserted)

    path = write_snapshot(build_snapshot(df, now=now, generation_mix=mix), snapshot_path)
    log.info("wrote %s (%d slots, %s)", path, len(df), df.attrs.get("source"))
    return {"slots": len(df), "inserted": inserted, "snapshot": str(path)}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snapshot", type=Path, default=DEFAULT_PATH)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--require-db", action="store_true")
    group.add_argument("--no-db", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    use_db = True if args.require_db else (False if args.no_db else None)
    run(args.snapshot, use_db=use_db)
    return 0


if __name__ == "__main__":
    sys.exit(main())

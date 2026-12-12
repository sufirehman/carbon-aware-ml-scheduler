"""Every 30 minutes: log the live NESO fw48h forecast (forecast_log) and generation mix (generation_mix).

    python -m jobs.forecast_logger           # needs DATABASE_URL (env or .env)
    python -m jobs.forecast_logger --force   # log even if a fetch was logged in the last 20 min

The primary scheduler is cron-job.org calling the web app's POST /api/cron/log-forecast
(web/lib/server/forecast-log.ts, the same rules in TypeScript). This script runs from GitHub
Actions as the backup: if a national fetch was logged in the last RECENT_MINUTES it skips, so
the two schedulers don't both log every half hour.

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

RECENT_MINUTES = 20  # keep in step with web/lib/server/forecast-log.ts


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


def recent_fetch(engine: Engine, now: pd.Timestamp, region: str = "national") -> Optional[pd.Timestamp]:
    """Latest fetched_at for `region` within RECENT_MINUTES before `now`, if any."""
    from sqlalchemy import func, select

    from api.models import ForecastLog

    since = (now - pd.Timedelta(minutes=RECENT_MINUTES)).to_pydatetime()
    with engine.connect() as conn:
        last = conn.execute(
            select(func.max(ForecastLog.fetched_at)).where(ForecastLog.region == region, ForecastLog.fetched_at > since)
        ).scalar()
    return None if last is None else pd.Timestamp(last)


def run(now: Optional[pd.Timestamp] = None, provider: Optional[NESOProvider] = None,
        engine: Optional[Engine] = None, force: bool = False) -> dict:
    from api import db

    if engine is None and db.database_url() is None:
        raise SystemExit("DATABASE_URL is not set (put it in .env locally, or in the environment)")
    now = (pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)).floor("min")
    engine = engine or db.get_engine()
    if not force:
        last = recent_fetch(engine, now)
        if last is not None:
            log.info("skipped: a national forecast was logged at %s (within %d min)", last, RECENT_MINUTES)
            return {"status": "skipped", "last_fetched_at": str(last)}

    provider = provider or NESOProvider()
    df = provider.fetch_live(now)  # raises on failure: never log fallback data
    inserted = log_forecast(engine, forecast_rows(df, now))
    log.info("logged %s of %d forecast slots", inserted, len(df))

    # The mix is secondary: if NESO's /generation fails, the forecast is still logged.
    mix = provider.get_generation_mix()
    mix_inserted = log_generation_mix(engine, mix_rows(mix, now)) if mix else 0
    if not mix:
        log.warning("generation mix unavailable this run")
    else:
        log.info("logged %s generation-mix rows", mix_inserted)
    return {"status": "logged", "slots": len(df), "inserted": inserted, "mix_inserted": mix_inserted}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="log even if a fetch was logged recently")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())

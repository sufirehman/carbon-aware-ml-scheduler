"""Backfill NESO history into forecast_log (provider "neso-history"): national and 14 regions.

    python -m jobs.backfill              # last 8 weeks; needs DATABASE_URL (env or .env)
    python -m jobs.backfill --weeks 12

Safe to re-run: rows are keyed by region + slot and refreshed in place. National rows carry
NESO's final forecast and the actual; regional rows only the forecast (NESO publishes no
regional actuals). The forecast logger tops up the last 24h on every run after this.
"""
from __future__ import annotations

import argparse
import logging
import sys
from typing import Optional

import pandas as pd
from sqlalchemy.engine import Engine

from camltc.providers import fetch_national_history, fetch_regional_history, region_key
from jobs.forecast_logger import history_rows, upsert_history

log = logging.getLogger("backfill")


def run(weeks: int = 8, now: Optional[pd.Timestamp] = None, engine: Optional[Engine] = None) -> dict:
    from api import db

    if engine is None and db.database_url() is None:
        raise SystemExit("DATABASE_URL is not set (put it in .env locally, or in the environment)")
    engine = engine or db.get_engine()
    now = (pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)).floor("min")
    start = (now - pd.Timedelta(weeks=weeks)).floor("D")

    national = fetch_national_history(start, now)
    n = upsert_history(engine, history_rows(national, now, "national"))
    log.info("national: %d slots %s -> %s, %d rows written", len(national),
             national["from"].min(), national["to"].max(), n)

    regional = fetch_regional_history(start, now)
    r = upsert_history(engine, [row for rid, df in regional.items() for row in history_rows(df, now, region_key(rid))])
    log.info("regional: %d regions, %d rows written", len(regional), r)
    return {"from": str(start), "to": str(now), "national_slots": len(national),
            "national_written": n, "regions": len(regional), "regional_written": r}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--weeks", type=int, default=8)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(weeks=args.weeks)
    return 0


if __name__ == "__main__":
    sys.exit(main())

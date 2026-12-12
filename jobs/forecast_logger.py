"""Every 30 minutes: log live NESO forecasts (forecast_log) and generation mixes (generation_mix).

Each run, in order (only the national forecast is required; the rest only warn on failure):
  1. national 48h forecast                      provider "neso", region "national"
  2. national generation mix (NESO /generation)
  3. 48h forecast + current mix for the 14 regions, one call   region "region:1".."region:14"
  4. history top-up: the last HISTORY_TOPUP_HOURS of NESO's historical data, national (with
     actuals) and regional, upserted as provider "neso-history" (see jobs/backfill.py)
  5. prune regional "neso" fetches and regional mixes older than REGIONAL_RETENTION_DAYS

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

from camltc.providers import (
    NESOProvider,
    fetch_all_regions,
    fetch_national_history,
    fetch_regional_history,
    region_key,
)

log = logging.getLogger("forecast_logger")

# Keep these in step with web/lib/server/forecast-log.ts.
RECENT_MINUTES = 20
HISTORY_TOPUP_HOURS = 24
REGIONAL_RETENTION_DAYS = 3
HISTORY_PROVIDER = "neso-history"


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


def history_rows(df: pd.DataFrame, fetched_at: pd.Timestamp, region: str) -> list[dict]:
    """Rows for provider "neso-history": NESO's final forecast (and actual), no lead time."""
    rows = forecast_rows(df, fetched_at, region)
    for r in rows:
        r["provider"] = HISTORY_PROVIDER
        r["lead_minutes"] = None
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


def upsert_history(engine: Engine, rows: list[dict], chunk: int = 2000) -> int:
    """Insert or refresh history slots (one row per region + slot). Returns rows written.

    A refresh keeps an existing actual if NESO's newer answer has none.
    """
    from api.models import ForecastLog

    if not rows:
        return 0
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    from sqlalchemy import func, text

    written = 0
    with engine.begin() as conn:
        for i in range(0, len(rows), chunk):
            stmt = insert(ForecastLog).values(rows[i:i + chunk])
            stmt = stmt.on_conflict_do_update(
                index_elements=["region", "slot_from"],
                index_where=text("provider = 'neso-history'"),
                set_={
                    "fetched_at": stmt.excluded.fetched_at,
                    "slot_to": stmt.excluded.slot_to,
                    "forecast": stmt.excluded.forecast,
                    "actual": func.coalesce(stmt.excluded.actual, ForecastLog.actual),
                    "intensity_index": stmt.excluded.intensity_index,
                },
            ).returning(ForecastLog.id)
            written += len(conn.execute(stmt).fetchall())
    return written


def prune_regional(engine: Engine, now: pd.Timestamp) -> tuple[int, int]:
    """Delete regional live fetches and regional mixes older than REGIONAL_RETENTION_DAYS."""
    from sqlalchemy import delete

    from api.models import ForecastLog, GenerationMix

    cutoff = (now - pd.Timedelta(days=REGIONAL_RETENTION_DAYS)).to_pydatetime()
    with engine.begin() as conn:
        f = conn.execute(delete(ForecastLog).where(
            ForecastLog.provider == "neso", ForecastLog.region != "national", ForecastLog.fetched_at < cutoff))
        m = conn.execute(delete(GenerationMix).where(
            GenerationMix.region != "national", GenerationMix.fetched_at < cutoff))
    return f.rowcount, m.rowcount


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
            select(func.max(ForecastLog.fetched_at)).where(
                ForecastLog.provider == "neso", ForecastLog.region == region, ForecastLog.fetched_at > since)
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

    result = {"status": "logged", "slots": len(df), "inserted": inserted, "mix_inserted": mix_inserted}
    result.update(log_regions(engine, now))
    result.update(top_up_history(engine, now))
    pruned = prune_regional(engine, now)
    result["pruned"] = {"forecast": pruned[0], "mix": pruned[1]}
    return result


def log_regions(engine: Engine, now: pd.Timestamp) -> dict:
    """The 14 regions' 48h forecasts and current mixes (one NESO call). Failure only warns."""
    try:
        frames, mixes = fetch_all_regions(now)
    except Exception as exc:
        log.warning("regional forecasts unavailable this run: %s", exc)
        return {"regions": 0, "regional_inserted": 0, "regional_mix_inserted": 0, "regional_error": str(exc)}
    rows = [r for rid, df in frames.items() for r in forecast_rows(df, now, region_key(rid))]
    mrows = [r for rid, mix in mixes.items() for r in mix_rows(mix, now, region_key(rid))]
    inserted = log_forecast(engine, rows)
    mix_inserted = log_generation_mix(engine, mrows)
    log.info("logged %s regional forecast rows (%d regions), %s regional mix rows", inserted, len(frames), mix_inserted)
    return {"regions": len(frames), "regional_inserted": inserted, "regional_mix_inserted": mix_inserted}


def top_up_history(engine: Engine, now: pd.Timestamp, hours: float = HISTORY_TOPUP_HOURS) -> dict:
    """Keep the heatmap and error band current: upsert the last `hours` of NESO history."""
    start = (now - pd.Timedelta(hours=hours)).floor("30min")
    written, errors = 0, []
    try:
        written += upsert_history(engine, history_rows(fetch_national_history(start, now), now, "national"))
    except Exception as exc:
        errors.append(f"national: {exc}")
    try:
        frames = fetch_regional_history(start, now)
        written += upsert_history(engine, [r for rid, df in frames.items()
                                           for r in history_rows(df, now, region_key(rid))])
    except Exception as exc:
        errors.append(f"regional: {exc}")
    for e in errors:
        log.warning("history top-up failed (%s)", e)
    log.info("history top-up: %s rows", written)
    out = {"history_written": written}
    if errors:
        out["history_error"] = "; ".join(errors)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="log even if a fetch was logged recently")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())

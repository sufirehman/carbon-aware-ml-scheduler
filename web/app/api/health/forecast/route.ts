import "server-only";
import { connection } from "next/server";
import { sqlFor } from "@/lib/server/db";
import { LIVE_PROVIDERS_SQL, type LiveProvider } from "@/lib/server/forecast-log";

/**
 * GET /api/health/forecast: does the site have a recent carbon forecast? For an uptime monitor
 * (cron-job.org), tuned to alert only when someone must act (see docs/OPERATIONS.md):
 *
 *   200 ok           newest live national fetch under 75 min old (the logger runs every 30 min)
 *   200 degraded     75 min to 24 h old: usually a NESO outage, which the logger rides out and
 *                    recovers from by itself, so no alert
 *   503 stale        no fresh forecast for 24 h, or none at all: one alert for a long outage
 *   503 unavailable  the database could not be queried (or DATABASE_URL is unset)
 *
 * A fetch from either source counts (Carbon Intensity API "neso" or NESO Data Portal
 * "neso-portal"); `source` says which one the newest came from. Public and unauthenticated, so
 * it returns only the age and the source: no forecast data, no error details.
 */
const FRESH_MINUTES = 75;
const ALERT_AFTER_MINUTES = 24 * 60;

const NO_STORE = { "Cache-Control": "no-store" };

type Health = {
  status: "ok" | "degraded" | "stale" | "unavailable";
  age_minutes: number | null;
  alert_after_minutes: number;
  source: LiveProvider | null;
};

const reply = (body: Health, status: number) => Response.json(body, { status, headers: NO_STORE });

export async function GET() {
  await connection(); // always evaluated per request, never prerendered or cached
  const url = process.env.DATABASE_URL;
  if (!url) return reply({ status: "unavailable", age_minutes: null, alert_after_minutes: ALERT_AFTER_MINUTES, source: null }, 503);
  try {
    // Age measured by the database clock. Live providers only: history top-ups also write
    // national rows stamped "now", which must not count as a live fetch.
    const rows = (await sqlFor(url).query(
      `SELECT floor(extract(epoch FROM now() - fetched_at) / 60)::int AS age, provider
       FROM forecast_log WHERE ${LIVE_PROVIDERS_SQL} AND region = 'national'
       ORDER BY fetched_at DESC LIMIT 1`,
    )) as { age: number | string | null; provider: LiveProvider | null }[];
    const raw = rows[0]?.age;
    const age = raw == null ? null : Math.max(0, Number(raw));
    const source = rows[0]?.provider ?? null;
    const status = age == null || age >= ALERT_AFTER_MINUTES ? "stale" : age < FRESH_MINUTES ? "ok" : "degraded";
    return reply({ status, age_minutes: age, alert_after_minutes: ALERT_AFTER_MINUTES, source }, status === "stale" ? 503 : 200);
  } catch (e) {
    // Driver errors can echo connection details: log the type only, return nothing.
    console.error(`health/forecast: database error (${e instanceof Error ? e.name : "error"})`);
    return reply({ status: "unavailable", age_minutes: null, alert_after_minutes: ALERT_AFTER_MINUTES, source: null }, 503);
  }
}

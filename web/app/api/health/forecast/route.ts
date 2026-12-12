import "server-only";
import { connection } from "next/server";
import { sqlFor } from "@/lib/server/db";

/**
 * GET /api/health/forecast: is the forecast logger still running?
 *
 * 200 when the newest live national fetch in forecast_log is under 75 minutes old (the logger
 * runs every 30 min, so one missed run still passes and two in a row fail); 503 otherwise.
 * Public and unauthenticated, so it returns only the age: no forecast data, no error details.
 * For an uptime monitor (cron-job.org, hourly, failure notifications on).
 */
const MAX_AGE_MINUTES = 75;

const NO_STORE = { "Cache-Control": "no-store" };

type Health = { status: "ok" | "stale" | "unavailable"; age_minutes: number | null; max_age_minutes: number };

const reply = (body: Health, status: number) => Response.json(body, { status, headers: NO_STORE });

export async function GET() {
  await connection(); // always evaluated per request, never prerendered or cached
  const url = process.env.DATABASE_URL;
  if (!url) return reply({ status: "unavailable", age_minutes: null, max_age_minutes: MAX_AGE_MINUTES }, 503);
  try {
    // Age measured by the database clock. provider = 'neso': history top-ups also write
    // national rows stamped "now", which must not count as a live fetch.
    const rows = (await sqlFor(url).query(
      `SELECT floor(extract(epoch FROM now() - max(fetched_at)) / 60)::int AS age
       FROM forecast_log WHERE provider = 'neso' AND region = 'national'`,
    )) as { age: number | string | null }[];
    const raw = rows[0]?.age;
    const age = raw == null ? null : Math.max(0, Number(raw));
    const ok = age != null && age < MAX_AGE_MINUTES;
    return reply({ status: ok ? "ok" : "stale", age_minutes: age, max_age_minutes: MAX_AGE_MINUTES }, ok ? 200 : 503);
  } catch (e) {
    // Driver errors can echo connection details: log the type only, return nothing.
    console.error(`health/forecast: database error (${e instanceof Error ? e.name : "error"})`);
    return reply({ status: "unavailable", age_minutes: null, max_age_minutes: MAX_AGE_MINUTES }, 503);
  }
}

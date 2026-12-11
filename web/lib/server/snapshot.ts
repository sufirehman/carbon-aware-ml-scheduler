import "server-only";

import { neon } from "@neondatabase/serverless";
import { cacheLife } from "next/cache";
import type { GridResponse, Slot } from "@/lib/api";
import { cleanestWindows, futureSlots, isoSeconds, slotValue } from "@/lib/grid-math";
// One real snapshot (captured by the forecast logger), bundled into the server build.
import bundledFallback from "@/public/snapshot-fallback.json";

const SIGNAL = "Average carbon intensity (NESO)";
const REGION = "GB (national)";
const DAY_MS = 24 * 3600_000;

interface Row {
  slot_from: string;
  slot_to: string;
  forecast: number | null;
  actual: number | null;
  intensity_index: string | null;
  fetched_at: string;
}

function summarise(slots: Slot[], now: number, meta: Pick<GridResponse, "source" | "detail" | "fetched_at">): GridResponse {
  const future = futureSlots(slots, now);
  const first = future[0];
  const kind = first?.actual != null ? "actual" : "forecast";
  return {
    region: REGION,
    signal: SIGNAL,
    ...meta,
    generated_at: isoSeconds(now),
    unit: "gCO2/kWh",
    current: first ? { from: first.from, to: first.to, intensity: slotValue(first), kind } : null,
    cleanest: cleanestWindows(future, now),
    // Not stored in forecast_log; the Grid page shows "not available".
    generation_mix: null,
    slots: future,
  };
}

/** Latest national fw48h forecast from forecast_log (written every 30 min by jobs/forecast_logger.py). */
async function fromDatabase(url: string, now: number): Promise<GridResponse | null> {
  const sql = neon(url);
  const rows = (await sql`
    SELECT to_char(slot_from AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS slot_from,
           to_char(slot_to AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS slot_to,
           forecast, actual, intensity_index,
           to_char(fetched_at AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS fetched_at
    FROM forecast_log
    WHERE region = 'national'
      AND fetched_at = (SELECT max(fetched_at) FROM forecast_log WHERE region = 'national')
    ORDER BY slot_from
  `) as Row[];
  if (rows.length === 0) return null;
  const fetchedAt = rows[0].fetched_at;
  const slots: Slot[] = rows.map((r) => ({
    from: r.slot_from,
    to: r.slot_to,
    forecast: r.forecast,
    actual: r.actual,
    index: r.intensity_index,
  }));
  return summarise(slots, now, {
    source: "live",
    fetched_at: fetchedAt,
    detail: `logged NESO forecast · fetched ${fetchedAt.slice(11, 16)} UTC`,
  });
}

/**
 * The bundled snapshot, shifted forward by whole days so it covers today (this keeps the
 * daily shape of the curve). The values are old, so it is always labelled "cached", and
 * fetched_at keeps the original capture time so the page shows its true age.
 */
function fromFallback(now: number, reason: string): GridResponse {
  const snap = bundledFallback as unknown as GridResponse;
  const first = snap.slots.length ? Date.parse(snap.slots[0].from) : now;
  const shift = Math.max(0, Math.floor((now - first) / DAY_MS)) * DAY_MS;
  const slots: Slot[] = snap.slots.map((s) => ({
    ...s,
    from: isoSeconds(Date.parse(s.from) + shift),
    to: isoSeconds(Date.parse(s.to) + shift),
    actual: null, // actuals belong to the capture day
  }));
  const captured = snap.fetched_at ?? snap.generated_at;
  console.warn(`snapshot: using bundled fallback (${reason})`);
  return summarise(slots, now, {
    source: "cached",
    fetched_at: captured,
    detail: `cached · bundled snapshot captured ${captured.slice(0, 16).replace("T", " ")} UTC, re-timed to today`,
  });
}

/** Cached for 5 minutes. A fallback is cached only briefly, so the database is retried soon. */
export async function loadSnapshot(): Promise<GridResponse> {
  "use cache";
  const now = Date.now();
  const url = process.env.DATABASE_URL;
  if (!url) {
    cacheLife("seconds");
    return fromFallback(now, "DATABASE_URL is not set");
  }
  try {
    const snap = await fromDatabase(url, now);
    if (snap && snap.slots.length > 0) {
      cacheLife({ stale: 60, revalidate: 300, expire: 3600 });
      return snap;
    }
    cacheLife("seconds");
    return fromFallback(now, snap ? "latest logged forecast has no future slots" : "forecast_log is empty");
  } catch (e) {
    cacheLife("seconds");
    // Never log the error object itself: driver errors can echo connection details.
    return fromFallback(now, `database unreachable: ${e instanceof Error ? e.name : "error"}`);
  }
}

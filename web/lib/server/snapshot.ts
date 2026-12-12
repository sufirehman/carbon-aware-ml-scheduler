import "server-only";

import { neon, type NeonQueryFunction } from "@neondatabase/serverless";
import { cacheLife } from "next/cache";
import type { GridResponse, Slot } from "@/lib/api";
import { cleanestWindows, futureSlots, isoSeconds, slotValue } from "@/lib/grid-math";
// One real snapshot (captured by the forecast logger), bundled into the server build.
import bundledFallback from "@/public/snapshot-fallback.json";

const SIGNAL = "Average carbon intensity (NESO)";
const REGION = "GB (national)";

interface ForecastRow {
  slot_from: string;
  slot_to: string;
  forecast: number | null;
  actual: number | null;
  intensity_index: string | null;
  fetched_at: string;
}

type Meta = Pick<GridResponse, "source" | "detail" | "fetched_at" | "generation_mix">;

/** Timestamps are never shifted: only slots that have not ended yet are kept. */
function summarise(slots: Slot[], now: number, meta: Meta): GridResponse {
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
    slots: future,
  };
}

const UTC = (col: string) => `to_char(${col} AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"')`;

/** Latest national generation mix (jobs/forecast_logger.py logs it with each forecast). */
async function latestMix(sql: NeonQueryFunction<false, false>): Promise<Record<string, number> | null> {
  try {
    const rows = (await sql.query(
      `SELECT fuel, percent FROM generation_mix
       WHERE region = 'national'
         AND fetched_at = (SELECT max(fetched_at) FROM generation_mix WHERE region = 'national')`,
    )) as { fuel: string; percent: number }[];
    return rows.length ? Object.fromEntries(rows.map((r) => [r.fuel, r.percent])) : null;
  } catch {
    return null; // the mix is secondary: serve the forecast without it
  }
}

/** Latest national fw48h forecast from forecast_log (written every 30 min by jobs/forecast_logger.py). */
async function fromDatabase(url: string, now: number): Promise<GridResponse | null> {
  // Keep Next's fetch cache out of it: the driver talks HTTP via fetch, and those responses would
  // otherwise be cached (15 min by default, persisting across builds) under loadSnapshot's own lifetime.
  const sql = neon(url, { fetchOptions: { cache: "no-store" } });
  const rows = (await sql.query(
    `SELECT ${UTC("slot_from")} AS slot_from, ${UTC("slot_to")} AS slot_to,
            forecast, actual, intensity_index, ${UTC("fetched_at")} AS fetched_at
     FROM forecast_log
     WHERE provider = 'neso' AND region = 'national'
       AND fetched_at = (SELECT max(fetched_at) FROM forecast_log WHERE provider = 'neso' AND region = 'national')
     ORDER BY slot_from`,
  )) as ForecastRow[];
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
    generation_mix: await latestMix(sql),
  });
}

/**
 * The bundled snapshot with its real timestamps, labelled "cached". Once its 48 hours have
 * passed it has no future slots and the pages say live data is unavailable.
 */
function fromFallback(now: number, reason: string): GridResponse {
  const snap = bundledFallback as unknown as GridResponse;
  const captured = snap.fetched_at ?? snap.generated_at;
  console.warn(`snapshot: using bundled fallback (${reason})`);
  return summarise(snap.slots, now, {
    source: "cached",
    fetched_at: captured,
    detail: `cached · bundled snapshot captured ${captured.slice(0, 16).replace("T", " ")} UTC`,
    generation_mix: snap.generation_mix ?? null,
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
    if (snap) {
      // The logger has stopped for over 48h. This is still the newest forecast there is,
      // so report its fetch time rather than the older bundled one.
      return { ...snap, source: "cached", detail: `cached · last logged forecast ${snap.fetched_at}` };
    }
    return fromFallback(now, "forecast_log is empty");
  } catch (e) {
    cacheLife("seconds");
    // Never log the error object itself: driver errors can echo connection details.
    return fromFallback(now, `database unreachable: ${e instanceof Error ? e.name : "error"}`);
  }
}

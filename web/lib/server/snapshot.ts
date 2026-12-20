import "server-only";

import type { NeonQueryFunction } from "@neondatabase/serverless";
import { cacheLife } from "next/cache";
import type { ErrorBand, GridResponse, Slot } from "@/lib/api";
import { cleanestWindows, futureSlots, isoSeconds, slotValue } from "@/lib/grid-math";
import { NATIONAL_NAME, regionName } from "@/lib/regions";
import { sqlFor, UTC } from "./db";
import { LIVE_PROVIDERS_SQL, PORTAL_PROVIDER } from "./forecast-log";
import { PORTAL_LABEL } from "./neso-portal";
// One real snapshot (captured by the forecast logger), bundled into the server build.
import bundledFallback from "@/public/snapshot-fallback.json";

const SIGNAL = "Average carbon intensity (NESO)";
/** When the Carbon Intensity API was down and the logger fell back to the portal. */
const PORTAL_SIGNAL = `Average carbon intensity (${PORTAL_LABEL})`;
const BAND_WEEKS = 8;
/** Same wording as camltc.grid.BAND_LABEL. */
const bandLabel = (n: number, regional: boolean) =>
  `estimated · 80% band from NESO forecast vs actual over the last ${BAND_WEEKS} weeks (n=${n} half-hours). ` +
  "This is short-lead error and likely understates uncertainty 24-48h ahead; measured by lead time in Phase 2." +
  (regional ? " National error profile applied: NESO publishes no regional actuals." : "");

/** forecast_log / generation_mix key: "national" or "region:13". */
const regionKey = (region: number | null) => (region == null ? "national" : `region:${region}`);

interface ForecastRow {
  slot_from: string;
  slot_to: string;
  forecast: number | null;
  actual: number | null;
  intensity_index: string | null;
  fetched_at: string;
  provider: string;
}

type Meta = Pick<GridResponse, "source" | "detail" | "fetched_at" | "generation_mix"> & {
  region: string;
  band?: ErrorBand | null;
  signal?: string;
};

/** Timestamps are never shifted: only slots that have not ended yet are kept. */
function summarise(slots: Slot[], now: number, meta: Meta): GridResponse {
  const future = futureSlots(slots, now);
  const first = future[0];
  const kind = first?.actual != null ? "actual" : "forecast";
  return {
    band: null,
    signal: SIGNAL,
    ...meta,
    generated_at: isoSeconds(now),
    unit: "gCO2/kWh",
    current: first ? { from: first.from, to: first.to, intensity: slotValue(first), kind } : null,
    cleanest: cleanestWindows(future, now),
    slots: future,
  };
}

/**
 * The generation mix logged with this forecast (same fetch time), or null. An older mix is never
 * shown: the page labels the mix with the forecast's fetch time. The portal publishes no mix.
 */
async function latestMix(sql: NeonQueryFunction<false, false>, key: string, fetchedAt: string): Promise<Record<string, number> | null> {
  try {
    const rows = (await sql.query(
      `SELECT fuel, percent FROM generation_mix WHERE region = $1 AND fetched_at = $2::timestamptz`,
      [key, fetchedAt],
    )) as { fuel: string; percent: number }[];
    return rows.length ? Object.fromEntries(rows.map((r) => [r.fuel, r.percent])) : null;
  } catch {
    return null; // the mix is secondary: serve the forecast without it
  }
}

/** The uncertainty band from national history (forecast vs actual), or null without enough of it. */
async function errorBand(sql: NeonQueryFunction<false, false>, regional: boolean): Promise<ErrorBand | null> {
  try {
    const rows = (await sql.query(
      `SELECT percentile_cont(0.1) WITHIN GROUP (ORDER BY (actual - forecast) / forecast) AS low,
              percentile_cont(0.9) WITHIN GROUP (ORDER BY (actual - forecast) / forecast) AS high,
              count(*)::int AS n
       FROM forecast_log
       WHERE provider = 'neso-history' AND region = 'national' AND forecast > 0 AND actual IS NOT NULL
         AND slot_from >= now() - make_interval(weeks => $1)`,
      [BAND_WEEKS],
    )) as { low: number | null; high: number | null; n: number }[];
    const r = rows[0];
    if (!r || r.n < 48 || r.low == null || r.high == null) return null;
    const round = (v: number) => Math.round(Number(v) * 10_000) / 10_000;
    return { low: round(r.low), high: round(r.high), n: r.n, weeks: BAND_WEEKS, label: bandLabel(r.n, regional) };
  } catch {
    return null; // the band is secondary
  }
}

/**
 * Latest 48h forecast for the region from forecast_log (logged every 30 min), from either source:
 * the Carbon Intensity API ("neso") or, when it was down, the NESO Data Portal ("neso-portal").
 */
async function fromDatabase(url: string, now: number, region: number | null): Promise<GridResponse | null> {
  const sql = sqlFor(url);
  const key = regionKey(region);
  const rows = (await sql.query(
    `SELECT ${UTC("slot_from")} AS slot_from, ${UTC("slot_to")} AS slot_to,
            forecast, actual, intensity_index, ${UTC("fetched_at")} AS fetched_at, provider
     FROM forecast_log
     WHERE ${LIVE_PROVIDERS_SQL} AND region = $1
       AND fetched_at = (SELECT max(fetched_at) FROM forecast_log WHERE ${LIVE_PROVIDERS_SQL} AND region = $1)
     ORDER BY slot_from`,
    [key],
  )) as ForecastRow[];
  if (rows.length === 0) return null;
  const fetchedAt = rows[0].fetched_at;
  const portal = rows[0].provider === PORTAL_PROVIDER;
  const slots: Slot[] = rows.map((r) => ({
    from: r.slot_from,
    to: r.slot_to,
    forecast: r.forecast,
    actual: r.actual,
    index: r.intensity_index,
  }));
  const [mix, band] = await Promise.all([latestMix(sql, key, fetchedAt), errorBand(sql, region != null)]);
  return summarise(slots, now, {
    region: regionName(region),
    source: "live",
    fetched_at: fetchedAt,
    ...(portal ? { signal: PORTAL_SIGNAL } : {}),
    detail: portal
      ? `logged NESO forecast from the ${PORTAL_LABEL} (Carbon Intensity API unavailable) · fetched ${fetchedAt.slice(11, 16)} UTC`
      : `logged NESO forecast · fetched ${fetchedAt.slice(11, 16)} UTC`,
    generation_mix: mix,
    band,
  });
}

/**
 * The bundled snapshot with its real timestamps, labelled "cached". Once its 48 hours have
 * passed it has no future slots and the pages say live data is unavailable.
 */
function fromFallback(now: number, reason: string, region: number | null): GridResponse {
  const snap = bundledFallback as unknown as GridResponse;
  const captured = snap.fetched_at ?? snap.generated_at;
  console.warn(`snapshot: using bundled fallback (${reason})`);
  // The bundled snapshot is national only: say so rather than label it as the region asked for.
  const regional = region != null ? ` (national data: ${regionName(region)} unavailable)` : "";
  return summarise(snap.slots, now, {
    region: NATIONAL_NAME,
    source: "cached",
    fetched_at: captured,
    detail: `cached · bundled snapshot captured ${captured.slice(0, 16).replace("T", " ")} UTC${regional}`,
    generation_mix: snap.generation_mix ?? null,
  });
}

/**
 * National (region null) or one of the 14 regions. Cached for 5 minutes per region. A fallback
 * is cached only briefly, so the database is retried soon.
 */
export async function loadSnapshot(region: number | null = null): Promise<GridResponse> {
  "use cache";
  const now = Date.now();
  const url = process.env.DATABASE_URL;
  if (!url) {
    cacheLife("seconds");
    return fromFallback(now, "DATABASE_URL is not set", region);
  }
  try {
    const snap = await fromDatabase(url, now, region);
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
    if (region != null) {
      // No rows for this region yet (e.g. the regional logger has not run): the logged national
      // forecast is newer than the bundled snapshot, so show that, clearly labelled as national.
      const national = await fromDatabase(url, now, null);
      if (national && national.slots.length > 0) {
        return {
          ...national,
          detail: `${national.detail} (national data: ${regionName(region)} not logged yet)`,
        };
      }
    }
    return fromFallback(now, "forecast_log has no forecast for this region", region);
  } catch (e) {
    cacheLife("seconds");
    // Never log the error object itself: driver errors can echo connection details.
    return fromFallback(now, `database unreachable: ${e instanceof Error ? e.name : "error"}`, region);
  }
}

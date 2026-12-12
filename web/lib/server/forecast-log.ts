import "server-only";

/**
 * Forecast logging for POST /api/cron/log-forecast: the same job as jobs/forecast_logger.py
 * (which still runs from GitHub Actions as a backup), writing the same tables with the same rules:
 *   - only live NESO data is logged; if NESO fails, nothing is written
 *   - fetched_at is floored to the minute; lead_minutes = slot start - fetched_at, floored at 0
 *   - re-runs for the same fetched_at are no-ops (ON CONFLICT DO NOTHING)
 *   - the generation mix is secondary: if it fails, the forecast is still logged
 *   - if a national fetch was logged in the last RECENT_MINUTES, the run is skipped, so the
 *     primary scheduler and the backup don't both log every half hour
 */
import { neon, type NeonQueryFunction } from "@neondatabase/serverless";

export const NESO_BASE = "https://api.carbonintensity.org.uk";
export const REGION = "national";
export const RECENT_MINUTES = 20;
const TIMEOUT_MS = 10_000;
const RETRIES = 2;
const BACKOFF_MS = 500;

export class NesoUnavailable extends Error {}

type Sql = NeonQueryFunction<false, false>;

export interface ForecastSlot {
  from: string;
  to: string;
  forecast: number | null;
  actual: number | null;
  index: string | null;
}

export type LogResult =
  | { status: "skipped"; reason: string; last_fetched_at: string }
  | { status: "logged"; fetched_at: string; slots: number; inserted: number; mix_inserted: number; mix_error?: string };

/** "2026-12-11T13:05Z", the timestamp format NESO's URLs use. */
const nesoMinute = (d: Date) => d.toISOString().slice(0, 16) + "Z";

export function floorToMinute(ms: number): Date {
  return new Date(Math.floor(ms / 60_000) * 60_000);
}

/** GET JSON with a timeout and exponential-backoff retries (as camltc.providers.neso.get_json). */
async function getJson(url: string): Promise<unknown> {
  let last: unknown;
  for (let attempt = 0; attempt <= RETRIES; attempt++) {
    try {
      const res = await fetch(url, {
        headers: { Accept: "application/json" },
        cache: "no-store",
        signal: AbortSignal.timeout(TIMEOUT_MS),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return await res.json();
    } catch (e) {
      last = e;
      if (attempt < RETRIES) await new Promise((r) => setTimeout(r, BACKOFF_MS * 2 ** attempt));
    }
  }
  throw new NesoUnavailable(`Carbon Intensity API unavailable: ${last instanceof Error ? last.message : String(last)}`);
}

export async function fetchForecast(fetchedAt: Date): Promise<ForecastSlot[]> {
  const payload = (await getJson(`${NESO_BASE}/intensity/${nesoMinute(fetchedAt)}/fw48h`)) as {
    data?: { from: string; to: string; intensity: { forecast?: number | null; actual?: number | null; index?: string | null } }[];
  };
  const slots = (payload.data ?? []).map((d) => ({
    from: new Date(d.from).toISOString(),
    to: new Date(d.to).toISOString(),
    forecast: d.intensity.forecast ?? null,
    actual: d.intensity.actual ?? null,
    index: d.intensity.index ?? null,
  }));
  if (slots.length === 0) throw new NesoUnavailable("Carbon Intensity API returned no slots");
  return slots;
}

export async function fetchGenerationMix(): Promise<Record<string, number>> {
  const payload = (await getJson(`${NESO_BASE}/generation`)) as {
    data?: { generationmix?: { fuel: string; perc: number }[] };
  };
  const mix = payload.data?.generationmix ?? [];
  if (mix.length === 0) throw new NesoUnavailable("generation mix missing from response");
  return Object.fromEntries(mix.map((g) => [g.fuel, Number(g.perc)]));
}

export function leadMinutes(slotFrom: string, fetchedAt: Date): number {
  return Math.max(0, Math.floor((Date.parse(slotFrom) - fetchedAt.getTime()) / 60_000));
}

/** Multi-row VALUES ($1,$2,...),(...) for `rows` of equal length. */
function values(rows: unknown[][]): { text: string; params: unknown[] } {
  const params: unknown[] = [];
  const text = rows
    .map((row) => `(${row.map((v) => (params.push(v), `$${params.length}`)).join(", ")})`)
    .join(", ");
  return { text, params };
}

async function recentFetch(sql: Sql, fetchedAt: Date): Promise<string | null> {
  const rows = (await sql.query(
    `SELECT to_char(max(fetched_at) AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS last
     FROM forecast_log
     WHERE region = $1 AND fetched_at > $2::timestamptz - make_interval(mins => $3)`,
    [REGION, fetchedAt.toISOString(), RECENT_MINUTES],
  )) as { last: string | null }[];
  return rows[0]?.last ?? null;
}

async function insertForecast(sql: Sql, slots: ForecastSlot[], fetchedAt: Date): Promise<number> {
  const at = fetchedAt.toISOString();
  const { text, params } = values(
    slots.map((s) => ["neso", REGION, at, s.from, s.to, leadMinutes(s.from, fetchedAt), s.forecast, s.actual, s.index]),
  );
  const rows = await sql.query(
    `INSERT INTO forecast_log
       (provider, region, fetched_at, slot_from, slot_to, lead_minutes, forecast, actual, intensity_index)
     VALUES ${text}
     ON CONFLICT (region, fetched_at, slot_from) DO NOTHING
     RETURNING id`,
    params,
  );
  return rows.length;
}

async function insertMix(sql: Sql, mix: Record<string, number>, fetchedAt: Date): Promise<number> {
  const at = fetchedAt.toISOString();
  const { text, params } = values(Object.entries(mix).map(([fuel, pct]) => ["neso", REGION, at, fuel, pct]));
  const rows = await sql.query(
    `INSERT INTO generation_mix (provider, region, fetched_at, fuel, percent)
     VALUES ${text}
     ON CONFLICT (region, fetched_at, fuel) DO NOTHING
     RETURNING id`,
    params,
  );
  return rows.length;
}

/** One logging run. `force` ignores the recent-fetch check (manual runs). */
export async function logForecast(databaseUrl: string, opts: { force?: boolean; now?: number } = {}): Promise<LogResult> {
  // no-store: never let Next's fetch cache serve or store a query (see snapshot.test.ts).
  const sql = neon(databaseUrl, { fetchOptions: { cache: "no-store" } });
  const fetchedAt = floorToMinute(opts.now ?? Date.now());

  if (!opts.force) {
    const last = await recentFetch(sql, fetchedAt);
    if (last) {
      return { status: "skipped", reason: `a national forecast was logged in the last ${RECENT_MINUTES} min`, last_fetched_at: last };
    }
  }

  const slots = await fetchForecast(fetchedAt); // throws NesoUnavailable: nothing is written
  const inserted = await insertForecast(sql, slots, fetchedAt);

  let mixInserted = 0;
  let mixError: string | undefined;
  try {
    mixInserted = await insertMix(sql, await fetchGenerationMix(), fetchedAt);
  } catch (e) {
    mixError = e instanceof Error ? e.message : String(e);
  }

  return {
    status: "logged",
    fetched_at: fetchedAt.toISOString().replace(".000Z", "Z"),
    slots: slots.length,
    inserted,
    mix_inserted: mixInserted,
    ...(mixError ? { mix_error: mixError } : {}),
  };
}

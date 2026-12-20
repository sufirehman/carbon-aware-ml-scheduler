import "server-only";

/**
 * Forecast logging for POST /api/cron/log-forecast: the same job as jobs/forecast_logger.py
 * (which still runs from GitHub Actions as a backup), writing the same tables with the same rules:
 *   - only live NESO data is logged. Source order: the Carbon Intensity API (provider "neso"),
 *     then, if it fails, the NESO Data Portal (provider "neso-portal", see neso-portal.ts). If both
 *     fail, nothing is written (the bundled fallback is never logged)
 *   - backoff: if the newest national fetch came from the portal, or is older than
 *     BACKOFF_AFTER_MINUTES (runs were missed: both sources failed), the API gets one attempt and
 *     no retries, and a failure skips its other calls (mix, regions,
 *     history): one probe per run while it is down, and back to normal as soon as it answers
 *   - fetched_at is floored to the minute; lead_minutes = slot start - fetched_at, floored at 0
 *   - re-runs for the same fetched_at are no-ops (ON CONFLICT DO NOTHING)
 *   - the generation mix is secondary: if it fails, the forecast is still logged
 *   - if a national fetch was logged in the last RECENT_MINUTES, the run is skipped, so the
 *     primary scheduler and the backup don't both log every half hour
 *   - also each run (failures only reported): the 14 regions' forecasts + current mix (one
 *     call), a HISTORY_TOPUP_HOURS top-up of NESO history (provider "neso-history", upserted),
 *     and pruning of regional fetches older than REGIONAL_RETENTION_DAYS
 */
import { neon, type NeonQueryFunction } from "@neondatabase/serverless";
import { fetchPortalNational, fetchPortalRegional, PORTAL_GAP_MS, PORTAL_LABEL, PortalUnavailable } from "./neso-portal";

export const NESO_BASE = "https://api.carbonintensity.org.uk";
export const REGION = "national";
export const RECENT_MINUTES = 20;
export const HISTORY_TOPUP_HOURS = 24;
export const REGIONAL_RETENTION_DAYS = 3;
/** Newest national fetch older than this means the last run(s) failed: back off the API. */
export const BACKOFF_AFTER_MINUTES = 45;
export const HISTORY_PROVIDER = "neso-history";
export const PRIMARY_PROVIDER = "neso";
export const PORTAL_PROVIDER = "neso-portal";
export type LiveProvider = typeof PRIMARY_PROVIDER | typeof PORTAL_PROVIDER;
/** SQL filter for live forecast fetches from either source (history rows excluded). */
export const LIVE_PROVIDERS_SQL = `provider IN ('${PRIMARY_PROVIDER}', '${PORTAL_PROVIDER}')`;
/** NESO's 14 DNO regions (ids 15-18 in its responses are country aggregates). */
export const REGION_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14];
export const regionKey = (id: number | null) => (id === null ? REGION : `region:${id}`);
// Time budget (the route's maxDuration is 60 s; cron-job.org calls with ?wait=1 and gives up at
// 30 s, and a timeout counts towards its auto-disable). While the API is backing off, a run
// is at most 8 s (1 attempt) + 10 s (portal) for the part that must finish. National must fit even when NESO is slow:
// 3 attempts x 8 s + backoff ~ 25.5 s worst case. Secondary fetches run in parallel after it:
// 2 attempts x 8 s ~ 16.5 s. Guard, inserts and pruning are well under a second each when warm.
const TIMEOUT_MS = 8_000;
const RETRIES = 2;
const SECONDARY_RETRIES = 1;
const BACKOFF_MS = 500;

export class NesoUnavailable extends Error {
  override name = "NesoUnavailable";
}

type Sql = NeonQueryFunction<false, false>;

export interface ForecastSlot {
  from: string;
  to: string;
  forecast: number | null;
  actual: number | null;
  index: string | null;
}

/** Milliseconds per step, plus the whole run. */
export type Timings = Partial<Record<"guard" | "national" | "mix" | "regional" | "history" | "prune" | "secondary", number>> & { total: number };

export type LogResult =
  | { status: "skipped"; reason: string; last_fetched_at: string; timings_ms: Timings }
  | {
      status: "logged";
      fetched_at: string;
      /** Where the national forecast came from: "neso" (Carbon Intensity API) or "neso-portal". */
      source: LiveProvider;
      /** Why the Carbon Intensity API was not used (only when source is "neso-portal"). */
      primary_error?: string;
      slots: number;
      inserted: number;
      mix_inserted: number;
      mix_error?: string;
      regions: number;
      regional_inserted: number;
      regional_mix_inserted: number;
      regional_error?: string;
      history_written: number;
      history_error?: string;
      pruned: { forecast: number; mix: number };
      timings_ms: Timings;
    };

type NesoSlot = { from: string; to: string; intensity: { forecast?: number | null; actual?: number | null; index?: string | null } };
type NesoRegion = { regionid: number; intensity: NesoSlot["intensity"]; generationmix?: { fuel: string; perc: number }[] };

/** "2026-12-11T13:05Z", the timestamp format NESO's URLs use. */
const nesoMinute = (d: Date) => d.toISOString().slice(0, 16) + "Z";

export function floorToMinute(ms: number): Date {
  return new Date(Math.floor(ms / 60_000) * 60_000);
}

/** GET JSON with a timeout and exponential-backoff retries (as camltc.providers.neso.get_json). */
async function getJson(url: string, retries = RETRIES): Promise<unknown> {
  let last: unknown;
  for (let attempt = 0; attempt <= retries; attempt++) {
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
      if (attempt < retries) await new Promise((r) => setTimeout(r, BACKOFF_MS * 2 ** attempt));
    }
  }
  throw new NesoUnavailable(`Carbon Intensity API unavailable: ${last instanceof Error ? last.message : String(last)}`);
}

const toSlot = (from: string, to: string, i: NesoSlot["intensity"], withActual = true): ForecastSlot => ({
  from: new Date(from).toISOString(),
  to: new Date(to).toISOString(),
  forecast: i.forecast ?? null,
  actual: withActual ? (i.actual ?? null) : null,
  index: i.index ?? null,
});

export async function fetchForecast(fetchedAt: Date, retries = RETRIES): Promise<ForecastSlot[]> {
  const payload = (await getJson(`${NESO_BASE}/intensity/${nesoMinute(fetchedAt)}/fw48h`, retries)) as { data?: NesoSlot[] };
  const slots = (payload.data ?? []).map((d) => toSlot(d.from, d.to, d.intensity));
  if (slots.length === 0) throw new NesoUnavailable("Carbon Intensity API returned no slots");
  return slots;
}

/** National half-hours starting in [start, end): forecast and actual. */
export async function fetchNationalHistory(start: Date, end: Date, retries = RETRIES): Promise<ForecastSlot[]> {
  const payload = (await getJson(`${NESO_BASE}/intensity/${nesoMinute(start)}/${nesoMinute(end)}`, retries)) as { data?: NesoSlot[] };
  return (payload.data ?? []).map((d) => toSlot(d.from, d.to, d.intensity)).filter((s) => inWindow(s, start, end));
}

/** All-regions payloads (fw48h or a history range): per-region slots + the first slot's mix. */
export function parseAllRegions(payload: { data?: { from: string; to: string; regions?: NesoRegion[] }[] | null }) {
  const slots = new Map<number, ForecastSlot[]>();
  const mixes = new Map<number, Record<string, number>>();
  for (const slot of payload.data ?? []) {
    for (const r of slot.regions ?? []) {
      if (!REGION_IDS.includes(r.regionid)) continue;
      const list = slots.get(r.regionid) ?? [];
      list.push(toSlot(slot.from, slot.to, r.intensity, false)); // NESO publishes no regional actuals
      slots.set(r.regionid, list);
      if (!mixes.has(r.regionid) && r.generationmix?.length) {
        mixes.set(r.regionid, Object.fromEntries(r.generationmix.map((g) => [g.fuel, Number(g.perc)])));
      }
    }
  }
  if (slots.size === 0) throw new NesoUnavailable("Carbon Intensity API returned no regional slots");
  return { slots, mixes };
}

export async function fetchAllRegions(fetchedAt: Date, retries = RETRIES) {
  return parseAllRegions((await getJson(`${NESO_BASE}/regional/intensity/${nesoMinute(fetchedAt)}/fw48h`, retries)) as never);
}

export async function fetchRegionalHistory(start: Date, end: Date, retries = RETRIES) {
  const { slots } = parseAllRegions(
    (await getJson(`${NESO_BASE}/regional/intensity/${nesoMinute(start)}/${nesoMinute(end)}`, retries)) as never,
  );
  for (const [id, list] of slots) slots.set(id, list.filter((s) => inWindow(s, start, end)));
  return slots;
}

const inWindow = (s: ForecastSlot, start: Date, end: Date) => {
  const t = Date.parse(s.from);
  return t >= start.getTime() && t < end.getTime();
};

export async function fetchGenerationMix(retries = RETRIES): Promise<Record<string, number>> {
  const payload = (await getJson(`${NESO_BASE}/generation`, retries)) as {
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
  // Live providers only: history top-ups also write region 'national' rows stamped "now".
  const rows = (await sql.query(
    `SELECT to_char(max(fetched_at) AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"') AS last
     FROM forecast_log
     WHERE ${LIVE_PROVIDERS_SQL} AND region = $1 AND fetched_at > $2::timestamptz - make_interval(mins => $3)`,
    [REGION, fetchedAt.toISOString(), RECENT_MINUTES],
  )) as { last: string | null }[];
  return rows[0]?.last ?? null;
}

/**
 * Should the API get only one attempt this run? Yes if the newest national live fetch came from
 * the portal, or is older than BACKOFF_AFTER_MINUTES (or there is none): runs were missed, so
 * the API was failing. Without the age rule a total outage (nothing written) never backs off.
 */
async function shouldBackOff(sql: Sql, fetchedAt: Date): Promise<boolean> {
  const rows = (await sql.query(
    `SELECT provider, floor(extract(epoch FROM $2::timestamptz - fetched_at) / 60)::int AS age
     FROM forecast_log WHERE ${LIVE_PROVIDERS_SQL} AND region = $1 ORDER BY fetched_at DESC LIMIT 1`,
    [REGION, fetchedAt.toISOString()],
  )) as { provider: LiveProvider; age: number | string }[];
  const last = rows[0];
  return !last || last.provider === PORTAL_PROVIDER || Number(last.age) >= BACKOFF_AFTER_MINUTES;
}

async function insertForecastRows(sql: Sql, rows: { region: string; s: ForecastSlot }[], fetchedAt: Date,
  provider: LiveProvider = PRIMARY_PROVIDER): Promise<number> {
  if (rows.length === 0) return 0;
  const at = fetchedAt.toISOString();
  const { text, params } = values(
    rows.map(({ region, s }) => [provider, region, at, s.from, s.to, leadMinutes(s.from, fetchedAt), s.forecast, s.actual, s.index]),
  );
  const out = await sql.query(
    `INSERT INTO forecast_log
       (provider, region, fetched_at, slot_from, slot_to, lead_minutes, forecast, actual, intensity_index)
     VALUES ${text}
     ON CONFLICT (region, fetched_at, slot_from) DO NOTHING
     RETURNING id`,
    params,
  );
  return out.length;
}

async function insertMix(sql: Sql, mix: Record<string, number>, fetchedAt: Date, region = REGION): Promise<number> {
  return insertMixRows(sql, [{ region, mix }], fetchedAt);
}

async function insertMixRows(sql: Sql, items: { region: string; mix: Record<string, number> }[], fetchedAt: Date): Promise<number> {
  const at = fetchedAt.toISOString();
  const rowsIn = items.flatMap(({ region, mix }) => Object.entries(mix).map(([fuel, pct]) => ["neso", region, at, fuel, pct]));
  if (rowsIn.length === 0) return 0;
  const { text, params } = values(rowsIn);
  const rows = await sql.query(
    `INSERT INTO generation_mix (provider, region, fetched_at, fuel, percent)
     VALUES ${text}
     ON CONFLICT (region, fetched_at, fuel) DO NOTHING
     RETURNING id`,
    params,
  );
  return rows.length;
}

/** Insert or refresh history slots (one row per region + slot); keeps a known actual. */
async function upsertHistory(sql: Sql, rows: { region: string; s: ForecastSlot }[], fetchedAt: Date): Promise<number> {
  if (rows.length === 0) return 0;
  const at = fetchedAt.toISOString();
  const { text, params } = values(
    rows.map(({ region, s }) => [HISTORY_PROVIDER, region, at, s.from, s.to, null, s.forecast, s.actual, s.index]),
  );
  const out = await sql.query(
    `INSERT INTO forecast_log
       (provider, region, fetched_at, slot_from, slot_to, lead_minutes, forecast, actual, intensity_index)
     VALUES ${text}
     ON CONFLICT (region, slot_from) WHERE provider = 'neso-history' DO UPDATE SET
       fetched_at = EXCLUDED.fetched_at, slot_to = EXCLUDED.slot_to, forecast = EXCLUDED.forecast,
       actual = COALESCE(EXCLUDED.actual, forecast_log.actual), intensity_index = EXCLUDED.intensity_index
     RETURNING id`,
    params,
  );
  return out.length;
}

async function pruneRegional(sql: Sql, fetchedAt: Date): Promise<{ forecast: number; mix: number }> {
  const cutoff = new Date(fetchedAt.getTime() - REGIONAL_RETENTION_DAYS * 86_400_000).toISOString();
  const f = await sql.query(
    `DELETE FROM forecast_log WHERE ${LIVE_PROVIDERS_SQL} AND region <> 'national' AND fetched_at < $1 RETURNING id`,
    [cutoff],
  );
  const m = await sql.query(`DELETE FROM generation_mix WHERE region <> 'national' AND fetched_at < $1 RETURNING id`, [cutoff]);
  return { forecast: f.length, mix: m.length };
}

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

export type StepName = "guard" | "national" | "mix" | "regional" | "history" | "prune" | "secondary";
/** Called as each step finishes (the route logs it), so a run cut short still shows how far it got. */
export type OnStep = (step: StepName, ms: number, outcome: string) => void;

export interface LogOptions {
  force?: boolean;
  now?: number;
  onStep?: OnStep;
}

/** Time a step; report it whether it succeeds or fails, then pass the result or error on. */
async function step<T>(name: StepName, timings: Partial<Record<StepName, number>>, onStep: OnStep | undefined,
  work: () => Promise<T>, describe: (v: T) => string = () => "ok"): Promise<T> {
  const t0 = performance.now();
  try {
    const v = await work();
    timings[name] = Math.round(performance.now() - t0);
    onStep?.(name, timings[name]!, describe(v));
    return v;
  } catch (e) {
    timings[name] = Math.round(performance.now() - t0);
    onStep?.(name, timings[name]!, `failed (${e instanceof Error ? e.name : "error"})`);
    throw e;
  }
}

/**
 * One logging run, in two steps. Step 1 (must succeed): the 20-minute guard, then the national
 * forecast: from the Carbon Intensity API, or from the NESO Data Portal if the API fails.
 * Step 2 (only after step 1; each part fails on its own): with the API, the national mix, the 14
 * regions and the 24h history top-up, all from the API; with the portal, the 14 regions and the
 * history top-up from the portal (it publishes no mix), and no further API calls. Then pruning
 * old regional rows. `force` skips the guard (manual runs).
 */
export async function logForecast(databaseUrl: string, opts: LogOptions = {}): Promise<LogResult> {
  // no-store: never let Next's fetch cache serve or store a query (see snapshot.test.ts).
  const sql = neon(databaseUrl, { fetchOptions: { cache: "no-store" } });
  const fetchedAt = floorToMinute(opts.now ?? Date.now());
  const started = performance.now();
  const timings: Partial<Record<StepName, number>> = {};
  const onStep = opts.onStep;

  if (!opts.force) {
    const last = await step("guard", timings, onStep, () => recentFetch(sql, fetchedAt), (v) => (v ? `skip (last ${v})` : "clear"));
    if (last) {
      return {
        status: "skipped",
        reason: `a national forecast was logged in the last ${RECENT_MINUTES} min`,
        last_fetched_at: last,
        timings_ms: { ...timings, total: Math.round(performance.now() - started) },
      };
    }
  }

  // Step 1: national. Throws NesoUnavailable (both sources failed, nothing written) or a database error.
  const national = await step(
    "national",
    timings,
    onStep,
    async (): Promise<NationalResult> => {
      // Backoff: the API was failing recently, so give it one attempt, no retries.
      const backoff = await shouldBackOff(sql, fetchedAt);
      let primaryError: string;
      try {
        const list = await fetchForecast(fetchedAt, backoff ? 0 : RETRIES);
        const inserted = await insertForecastRows(sql, list.map((s) => ({ region: REGION, s })), fetchedAt);
        return { source: PRIMARY_PROVIDER, slots: list, inserted, backoff };
      } catch (e) {
        if (!(e instanceof NesoUnavailable)) throw e; // database error
        primaryError = e.message;
      }
      let portal: Awaited<ReturnType<typeof fetchPortalNational>>;
      try {
        portal = await fetchPortalNational(fetchedAt);
      } catch (e) {
        if (!(e instanceof PortalUnavailable)) throw e; // a fault in our code, not upstream
        throw new NesoUnavailable(`${primaryError}; ${e.message}`);
      }
      const inserted = await insertForecastRows(sql, portal.forecast.map((s) => ({ region: REGION, s })), fetchedAt, PORTAL_PROVIDER);
      return { source: PORTAL_PROVIDER, slots: portal.forecast, inserted, backoff, primaryError, history: portal.history };
    },
    (v) =>
      `ok (source=${v.source}, ${v.slots.length} slots, ${v.inserted} inserted)` +
      (v.primaryError ? ` after Carbon Intensity API failed${v.backoff ? " (backoff: 1 attempt)" : ""}: ${v.primaryError}` : ""),
  );

  // Step 2: secondary; each part fails on its own without undoing step 1.
  const t2 = performance.now();
  const historyStart = new Date(Math.floor((fetchedAt.getTime() - HISTORY_TOPUP_HOURS * 3_600_000) / 1_800_000) * 1_800_000);
  const regionalRows = (bySlot: Map<number, ForecastSlot[]>) =>
    [...bySlot].flatMap(([id, list]) => list.map((s) => ({ region: regionKey(id), s })));
  let mix: PromiseSettledResult<number>;
  let regions: PromiseSettledResult<{ regions: number; inserted: number; mixInserted: number }>;
  let history: PromiseSettledResult<PromiseSettledResult<number>[]>;

  if (national.source === PRIMARY_PROVIDER) {
    [mix, regions, history] = await Promise.allSettled([
      step("mix", timings, onStep, () => fetchGenerationMix(SECONDARY_RETRIES).then((m) => insertMix(sql, m, fetchedAt)), (n) => `ok (${n} rows)`),
      step(
        "regional",
        timings,
        onStep,
        () =>
          fetchAllRegions(fetchedAt, SECONDARY_RETRIES).then(async ({ slots: bySlot, mixes }) => ({
            regions: bySlot.size,
            inserted: await insertForecastRows(sql, regionalRows(bySlot), fetchedAt),
            mixInserted: await insertMixRows(sql, [...mixes].map(([id, m]) => ({ region: regionKey(id), mix: m })), fetchedAt),
          })),
        (v) => `ok (${v.regions} regions, ${v.inserted} rows)`,
      ),
      step(
        "history",
        timings,
        onStep,
        () =>
          Promise.allSettled([
            fetchNationalHistory(historyStart, fetchedAt, SECONDARY_RETRIES).then((list) =>
              upsertHistory(sql, list.map((s) => ({ region: REGION, s })), fetchedAt),
            ),
            fetchRegionalHistory(historyStart, fetchedAt, SECONDARY_RETRIES).then((bySlot) => upsertHistory(sql, regionalRows(bySlot), fetchedAt)),
          ]),
        (r) => `ok (${r.filter((x) => x.status === "fulfilled").length}/2 parts)`,
      ),
    ]);
  } else {
    // Portal mode: no more Carbon Intensity API calls this run. One more datastore request
    // (regional), PORTAL_GAP_MS after the national one; history comes from the same two responses.
    mix = { status: "rejected", reason: new Error(`skipped: Carbon Intensity API down and the ${PORTAL_LABEL} publishes no generation mix`) };
    onStep?.("mix", 0, "skipped (Carbon Intensity API down)");
    let regionalHistory: Map<number, ForecastSlot[]> | null = null;
    [regions] = await Promise.allSettled([
      step(
        "regional",
        timings,
        onStep,
        async () => {
          await new Promise((r) => setTimeout(r, PORTAL_GAP_MS));
          const portal = await fetchPortalRegional(fetchedAt);
          regionalHistory = portal.history;
          return { regions: portal.forecast.size, inserted: await insertForecastRows(sql, regionalRows(portal.forecast), fetchedAt, PORTAL_PROVIDER), mixInserted: 0 };
        },
        (v) => `ok (source=${PORTAL_PROVIDER}, ${v.regions} regions, ${v.inserted} rows)`,
      ),
    ]);
    [history] = await Promise.allSettled([
      step(
        "history",
        timings,
        onStep,
        () =>
          Promise.allSettled([
            upsertHistory(sql, (national.history ?? []).map((s) => ({ region: REGION, s })), fetchedAt),
            regionalHistory ? upsertHistory(sql, regionalRows(regionalHistory), fetchedAt) : Promise.reject(new Error("regional portal fetch failed")),
          ]),
        (r) => `ok (source=${PORTAL_PROVIDER}, ${r.filter((x) => x.status === "fulfilled").length}/2 parts)`,
      ),
    ]);
  }
  const [natHist, regHist] = history.status === "fulfilled" ? history.value : [history, history];
  const historyErrors = [natHist, regHist]
    .map((r, i) => (r.status === "rejected" ? `${i === 0 ? "national" : "regional"}: ${message(r.reason)}` : null))
    .filter(Boolean);

  let pruned = { forecast: 0, mix: 0 };
  try {
    pruned = await step("prune", timings, onStep, () => pruneRegional(sql, fetchedAt), (v) => `ok (${v.forecast} forecast, ${v.mix} mix rows)`);
  } catch {
    // pruning is housekeeping; the next run retries it
  }
  timings.secondary = Math.round(performance.now() - t2);

  return {
    status: "logged",
    fetched_at: fetchedAt.toISOString().replace(".000Z", "Z"),
    source: national.source,
    ...(national.primaryError ? { primary_error: national.primaryError } : {}),
    slots: national.slots.length,
    inserted: national.inserted,
    mix_inserted: mix.status === "fulfilled" ? mix.value : 0,
    ...(mix.status === "rejected" ? { mix_error: message(mix.reason) } : {}),
    regions: regions.status === "fulfilled" ? regions.value.regions : 0,
    regional_inserted: regions.status === "fulfilled" ? regions.value.inserted : 0,
    regional_mix_inserted: regions.status === "fulfilled" ? regions.value.mixInserted : 0,
    ...(regions.status === "rejected" ? { regional_error: message(regions.reason) } : {}),
    history_written:
      (natHist.status === "fulfilled" ? natHist.value : 0) + (regHist.status === "fulfilled" ? regHist.value : 0),
    ...(historyErrors.length ? { history_error: historyErrors.join("; ") } : {}),
    pruned,
    timings_ms: { ...timings, total: Math.round(performance.now() - started) },
  };
}

interface NationalResult {
  source: LiveProvider;
  slots: ForecastSlot[];
  inserted: number;
  /** The API had failed last run, so it got one attempt. */
  backoff: boolean;
  primaryError?: string;
  /** Portal only: the last 24h from the same response, for the history top-up. */
  history?: ForecastSlot[];
}

import "server-only";

/**
 * Fallback carbon-intensity source: the NESO Data Portal (CKAN at api.neso.energy), used only
 * when the Carbon Intensity API (api.carbonintensity.org.uk) fails. Same NESO forecasts, published
 * as two datastore tables updated hourly:
 *   national-carbon-intensity-forecast  datetime, forecast, actual, index
 *   regional-carbon-intensity-forecast  datetime + one forecast column per DNO region (no index, no mix)
 * `datetime` is the slot start in UTC (checked against logged API history: identical values).
 * The tables hold empty placeholder rows ahead of the published forecast, so a slot counts only
 * when it has a forecast, and a fetch counts only when the current half-hour has one.
 *
 * NESO's limits: at most 1 request/s to CKAN and 2 requests/min to the datastore. One logging run
 * makes at most 2 datastore requests (national, then regional, PORTAL_GAP_MS apart); each covers
 * the last 24h (history top-up) and the next 48h in a single call. Mirrors camltc/providers/neso_portal.py.
 */
import type { ForecastSlot } from "./forecast-log"; // types only: forecast-log imports this module

export const PORTAL_URL = "https://api.neso.energy/api/3/action/datastore_search";
export const PORTAL_NATIONAL_RESOURCE = "0e5fde43-2de7-4fb4-833d-c7bca3b658b0";
export const PORTAL_REGIONAL_RESOURCE = "c16b0e19-c02a-44a8-ba05-4db2c0545a2a";
export const PORTAL_LABEL = "NESO Data Portal";
/** Pause between the two datastore calls of one run (NESO asks for at most 1 request/s). */
export const PORTAL_GAP_MS = 1_100;
const TIMEOUT_MS = 10_000;
const HALF_HOUR = 1_800_000;
const HISTORY_SLOTS = 48; // 24h back
const FORECAST_SLOTS = 97; // the current slot + 48h ahead

/** Portal column names for regions 1-14 (spelling as published: "and", not "&"). */
export const PORTAL_REGION_COLUMNS: Record<number, string> = {
  1: "North Scotland",
  2: "South Scotland",
  3: "North West England",
  4: "North East England",
  5: "Yorkshire",
  6: "North Wales and Merseyside",
  7: "South Wales",
  8: "West Midlands",
  9: "East Midlands",
  10: "East England",
  11: "South West England",
  12: "South England",
  13: "London",
  14: "South East England",
};

export class PortalUnavailable extends Error {
  override name = "PortalUnavailable";
}

type Row = Record<string, unknown> & { datetime: string };

export interface PortalSplit<T> {
  /** Slots from the current half-hour on (to the 48h horizon). */
  forecast: T;
  /** Slots that ended within the last 24h, for the neso-history top-up. */
  history: T;
}

const slotStart = (ms: number) => Math.floor(ms / HALF_HOUR) * HALF_HOUR;
/** "2026-12-20T17:30:00", the portal's datetime format (UTC, no zone). */
const portalTime = (ms: number) => new Date(ms).toISOString().slice(0, 19);

/** The exact slot starts one fetch asks for: the last 24h, the current slot, the next 48h. */
export function portalWindow(fetchedAt: Date): string[] {
  const current = slotStart(fetchedAt.getTime());
  return Array.from({ length: HISTORY_SLOTS + FORECAST_SLOTS }, (_, i) => portalTime(current + (i - HISTORY_SLOTS) * HALF_HOUR));
}

const num = (v: unknown): number | null => {
  if (v === null || v === undefined || v === "") return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
};

/** One datastore_search call (POST: the slot list is too long for a URL). No retries: callers pace themselves. */
async function search(resource: string, fetchedAt: Date): Promise<Row[]> {
  const window = portalWindow(fetchedAt);
  let res: Response;
  try {
    res = await fetch(PORTAL_URL, {
      method: "POST",
      headers: { Accept: "application/json", "Content-Type": "application/json" },
      body: JSON.stringify({ resource_id: resource, filters: { datetime: window }, sort: "datetime", limit: window.length + 10 }),
      cache: "no-store",
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
  } catch (e) {
    throw new PortalUnavailable(`NESO Data Portal unavailable: ${e instanceof Error ? e.message : String(e)}`);
  }
  if (!res.ok) throw new PortalUnavailable(`NESO Data Portal unavailable: HTTP ${res.status}`);
  const body = (await res.json().catch(() => null)) as { success?: boolean; result?: { records?: Row[] } } | null;
  if (!body?.success || !Array.isArray(body.result?.records)) throw new PortalUnavailable("NESO Data Portal returned no records");
  return body.result.records;
}

function toSlot(row: Row, forecast: number | null, actual: number | null, index: string | null): ForecastSlot {
  const from = Date.parse(`${row.datetime.slice(0, 19)}Z`);
  return {
    from: new Date(from).toISOString(),
    to: new Date(from + HALF_HOUR).toISOString(),
    forecast,
    actual,
    index,
  };
}

/** Split slots that have a forecast at the current half-hour; require the current one to be published. */
function split(slots: ForecastSlot[], fetchedAt: Date, what: string): PortalSplit<ForecastSlot[]> {
  const current = slotStart(fetchedAt.getTime());
  const forecast = slots.filter((s) => Date.parse(s.from) >= current);
  if (forecast.length === 0 || Date.parse(forecast[0].from) !== current) {
    throw new PortalUnavailable(`NESO Data Portal has no ${what} forecast for the current half-hour`);
  }
  return { forecast, history: slots.filter((s) => Date.parse(s.from) < current) };
}

export function parsePortalNational(rows: Row[], fetchedAt: Date): PortalSplit<ForecastSlot[]> {
  const slots = rows
    .map((r) => toSlot(r, num(r.forecast), num(r.actual), typeof r.index === "string" && r.index ? r.index : null))
    .filter((s) => s.forecast != null)
    .sort((a, b) => a.from.localeCompare(b.from));
  return split(slots, fetchedAt, "national");
}

export function parsePortalRegional(rows: Row[], fetchedAt: Date): PortalSplit<Map<number, ForecastSlot[]>> {
  const forecast = new Map<number, ForecastSlot[]>();
  const history = new Map<number, ForecastSlot[]>();
  for (const id of Object.keys(PORTAL_REGION_COLUMNS).map(Number)) {
    const slots = rows
      .map((r) => toSlot(r, num(r[PORTAL_REGION_COLUMNS[id]]), null, null)) // no regional actuals or index
      .filter((s) => s.forecast != null)
      .sort((a, b) => a.from.localeCompare(b.from));
    try {
      const parts = split(slots, fetchedAt, "regional");
      forecast.set(id, parts.forecast);
      if (parts.history.length) history.set(id, parts.history);
    } catch {
      // this region is not published for now; the others still count
    }
  }
  if (forecast.size === 0) throw new PortalUnavailable("NESO Data Portal has no regional forecast for the current half-hour");
  return { forecast, history };
}

export async function fetchPortalNational(fetchedAt: Date): Promise<PortalSplit<ForecastSlot[]>> {
  return parsePortalNational(await search(PORTAL_NATIONAL_RESOURCE, fetchedAt), fetchedAt);
}

export async function fetchPortalRegional(fetchedAt: Date): Promise<PortalSplit<Map<number, ForecastSlot[]>>> {
  return parsePortalRegional(await search(PORTAL_REGIONAL_RESOURCE, fetchedAt), fetchedAt);
}

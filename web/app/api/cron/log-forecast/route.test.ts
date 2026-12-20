/**
 * POST /api/cron/log-forecast. NESO (Carbon Intensity API and Data Portal) and Neon are faked at
 * the fetch level, so these tests see exactly which HTTP requests the route would make, and what
 * it would write.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("server-only", () => ({}));
// after() needs a live Next request scope; capture the background task instead and run it by hand.
const background = vi.hoisted(() => [] as (() => unknown)[]);
vi.mock("next/server", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/server")>()),
  after: (task: () => unknown) => void background.push(task),
}));

import { POST } from "./route";

const SECRET = "test-secret-0123456789abcdef";
const DB_URL = "postgresql://user:pass@ep-test-000000.c-3.eu-west-2.aws.neon.tech/neondb?sslmode=require";
const NOW = new Date("2026-12-12T09:10:30Z"); // fetched_at floors to 09:10:00

type Call = { url: string; init?: RequestInit };

interface FakeOptions {
  recent?: string | null; // max(fetched_at) within the window, or null
  nesoDown?: boolean;
  mixDown?: boolean;
  regionsDown?: boolean;
  historyDown?: boolean;
  /** NESO Data Portal: "up" (default), "down" (HTTP 503) or "empty" (placeholder rows only, as in Dec 2026). */
  portal?: "up" | "down" | "empty";
  /** Provider of the newest national live fetch (the backoff check); null for none. */
  lastProvider?: string | null;
  /** Its age in minutes at the run's fetch time (default 30: the previous run). */
  lastAge?: number;
}

const PORTAL_NATIONAL = "0e5fde43-2de7-4fb4-833d-c7bca3b658b0";
const PORTAL_REGIONAL = "c16b0e19-c02a-44a8-ba05-4db2c0545a2a";
const CURRENT_SLOT = "2026-12-12T09:00:00"; // NOW's half-hour, in the portal's datetime format

/** Portal records for the requested slot starts: values for the current slot + 2 ahead and the 2 before, placeholders elsewhere. */
function portalRecords(resource: string, datetimes: string[], empty: boolean) {
  const cur = Date.parse(`${CURRENT_SLOT}Z`);
  return datetimes.map((dt, i) => {
    const k = (Date.parse(`${dt}Z`) - cur) / 1800_000; // slots from now
    const has = !empty && k >= -2 && k <= 2;
    if (resource === PORTAL_NATIONAL) {
      return { _id: i, datetime: dt, forecast: has ? 160 + k : null, actual: has && k < 0 ? 170 + k : null, index: has ? "moderate" : null };
    }
    return { _id: i, datetime: dt, London: has ? 210 + k : null, "North Scotland": has ? 5 : null, "South Wales": null };
  });
}

const fmt = (d: Date) => d.toISOString().slice(0, 16) + "Z";
const halfHours = (startUtc: number, n: number) =>
  Array.from({ length: n }, (_, i) => {
    const from = new Date(startUtc + i * 1800_000);
    return { from: fmt(from), to: fmt(new Date(from.getTime() + 1800_000)) };
  });
const regionEntry = (id: number, forecast: number) => ({
  regionid: id,
  shortname: `r${id}`,
  intensity: { forecast, index: "low" },
  generationmix: [{ fuel: "wind", perc: 60 + id }, { fuel: "gas", perc: 5 }],
});

/** Fakes NESO (national, regional, history, generation) and Neon's HTTP endpoint; records every call. */
function fakeServices(opts: FakeOptions = {}) {
  const calls: Call[] = [];
  const queries: { query: string; params: unknown[] }[] = [];
  const json = (body: unknown, status = 200) =>
    new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } });
  const neon = (fields: string[], rows: unknown[][]) =>
    json({ fields: fields.map((name) => ({ name, dataTypeID: 25, format: "text" })), rows, command: "SELECT", rowCount: rows.length, rowAsArray: true });

  const fetchMock = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
    const url = String(input);
    calls.push({ url, init });
    if (url.startsWith("https://api.neso.energy/")) {
      if (opts.portal === "down") return new Response("<html>Cloudflare</html>", { status: 503 });
      const body = JSON.parse(String(init?.body)) as { resource_id: string; filters: { datetime: string[] } };
      return json({ success: true, result: { records: portalRecords(body.resource_id, body.filters.datetime, opts.portal === "empty") } });
    }
    if (url.includes("carbonintensity.org.uk/regional/intensity/")) {
      if (url.endsWith("/fw48h")) {
        if (opts.regionsDown) return json({ error: "down" }, 503);
        // Regions 13 and 15: 15 is a country aggregate and must be ignored.
        return json({ data: halfHours(Date.UTC(2026, 11, 12, 9, 0), 2).map((t, i) => ({ ...t, regions: [regionEntry(13, 200 + i), regionEntry(15, 1)] })) });
      }
      if (opts.historyDown) return json({ error: "down" }, 503);
      // History from 2026-12-11T09:00Z; NESO also returns the slot ending at `from` (08:30), which is dropped.
      return json({ data: halfHours(Date.UTC(2026, 11, 11, 8, 30), 3).map((t) => ({ ...t, regions: [regionEntry(13, 250)] })) });
    }
    if (url.includes("carbonintensity.org.uk/intensity/") && !url.endsWith("/fw48h")) {
      if (opts.historyDown) return json({ error: "down" }, 503);
      return json({
        data: halfHours(Date.UTC(2026, 11, 11, 8, 30), 3).map((t, i) => ({ ...t, intensity: { forecast: 180, actual: 170 + i, index: "high" } })),
      });
    }
    if (url.includes("carbonintensity.org.uk/intensity/")) {
      if (opts.nesoDown) return json({ error: "down" }, 503);
      return json({
        data: halfHours(Date.UTC(2026, 11, 12, 9, 0), 3).map((t, i) => ({
          ...t,
          intensity: { forecast: 150 - i, actual: i === 0 ? 149 : null, index: "moderate" },
        })),
      });
    }
    if (url.endsWith("carbonintensity.org.uk/generation")) {
      if (opts.mixDown) return json({ error: "down" }, 500);
      return json({ data: { generationmix: [{ fuel: "wind", perc: 41.5 }, { fuel: "gas", perc: 22 }] } });
    }
    // Neon HTTP endpoint
    const { query, params } = JSON.parse(String(init?.body)) as { query: string; params: unknown[] };
    queries.push({ query, params });
    if (query.includes("max(fetched_at)")) return neon(["last"], [[opts.recent ?? null]]);
    if (query.startsWith("SELECT provider, floor(")) {
      const last = opts.lastProvider === undefined ? "neso" : opts.lastProvider;
      return neon(["provider", "age"], last ? [[last, String(opts.lastAge ?? 30)]] : []);
    }
    if (query.startsWith("INSERT INTO forecast_log")) return neon(["id"], params.map((_, i) => [String(i)]).slice(0, params.length / 9));
    if (query.startsWith("INSERT INTO generation_mix")) return neon(["id"], params.map((_, i) => [String(i)]).slice(0, params.length / 5));
    if (query.startsWith("DELETE FROM forecast_log")) return neon(["id"], [["1"], ["2"]]);
    if (query.startsWith("DELETE FROM generation_mix")) return neon(["id"], [["1"]]);
    throw new Error(`unexpected request ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return { calls, queries };
}

const post = (headers: Record<string, string> = {}, query = "") =>
  POST(new Request(`https://caml-tc.example/api/cron/log-forecast${query}`, { method: "POST", headers }));
/** Synchronous run (?wait=1), so a test sees the result in the response. */
const authed = (query = "") => post({ authorization: `Bearer ${SECRET}` }, query ? `${query}&wait=1` : "?wait=1");
/** The default, as cron-job.org calls it: 202 now, logging after the response. */
const scheduled = (query = "") => post({ authorization: `Bearer ${SECRET}` }, query);

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(NOW);
  vi.stubEnv("CRON_SECRET", SECRET);
  vi.stubEnv("DATABASE_URL", DB_URL);
  vi.spyOn(console, "error").mockImplementation(() => {});
  vi.spyOn(console, "log").mockImplementation(() => {});
  background.length = 0;
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("auth", () => {
  it.each([
    ["no header", {}],
    ["wrong secret", { authorization: "Bearer nope" }],
    ["secret without Bearer", { authorization: SECRET }],
    ["secret with extra text", { authorization: `Bearer ${SECRET}x` }],
  ])("rejects %s with 401 and touches nothing", async (_name, headers) => {
    const { calls } = fakeServices();
    const res = await post(headers as Record<string, string>);
    expect(res.status).toBe(401);
    expect(calls).toHaveLength(0);
  });

  it("refuses every request when CRON_SECRET is unset (never open by default)", async () => {
    vi.stubEnv("CRON_SECRET", "");
    const { calls } = fakeServices();
    const res = await post({ authorization: "Bearer " });
    expect(res.status).toBe(503);
    expect(calls).toHaveLength(0);
  });
});

describe("logging", () => {
  it("logs the forecast and mix with the same rules as the Python logger", async () => {
    const { queries } = fakeServices();
    const res = await authed();
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({
      status: "logged",
      fetched_at: "2026-12-12T09:10:00Z",
      source: "neso",
      slots: 3,
      inserted: 3,
      mix_inserted: 2,
      regions: 1,
      regional_inserted: 2,
      regional_mix_inserted: 2,
      history_written: 4, // 2 national + 2 regional slots inside the 24h window
      pruned: { forecast: 2, mix: 1 },
      timings_ms: expect.objectContaining({ guard: expect.any(Number), national: expect.any(Number), total: expect.any(Number) }),
    });

    const forecast = queries.find((q) => q.query.startsWith("INSERT INTO forecast_log") && q.params[1] === "national" && q.params[0] === "neso")!;
    expect(forecast.query).toContain("ON CONFLICT (region, fetched_at, slot_from) DO NOTHING");
    const rows = [0, 1, 2].map((i) => forecast.params.slice(i * 9, i * 9 + 9));
    // provider, region, fetched_at (floored to the minute), slot_from, slot_to, lead_minutes, forecast, actual, index.
    // The driver sends parameters as text (Postgres text protocol), so numbers arrive as strings.
    expect(rows[0]).toEqual(["neso", "national", "2026-12-12T09:10:00.000Z", "2026-12-12T09:00:00.000Z", "2026-12-12T09:30:00.000Z", "0", "150", "149", "moderate"]);
    expect(rows.map((r) => r[5])).toEqual(["0", "20", "50"]); // lead minutes, floored at 0 for the current slot
    expect(rows[1][7]).toBeNull(); // no actual yet

    const mix = queries.find((q) => q.query.startsWith("INSERT INTO generation_mix") && q.params[1] === "national")!;
    expect(mix.query).toContain("ON CONFLICT (region, fetched_at, fuel) DO NOTHING");
    expect(mix.params).toEqual(["neso", "national", "2026-12-12T09:10:00.000Z", "wind", "41.5", "neso", "national", "2026-12-12T09:10:00.000Z", "gas", "22"]);
  });

  it("requests NESO from the floored fetch time", async () => {
    const { calls } = fakeServices();
    await authed();
    expect(calls.some((c) => c.url === "https://api.carbonintensity.org.uk/intensity/2026-12-12T09:10Z/fw48h")).toBe(true);
  });

  it("logs the 14 regions' forecasts and current mix, ignoring country aggregates", async () => {
    const { queries } = fakeServices();
    await authed();
    const regional = queries.find((q) => q.query.startsWith("INSERT INTO forecast_log") && q.params[1] === "region:13")!;
    expect(regional.query).toContain("ON CONFLICT (region, fetched_at, slot_from) DO NOTHING");
    expect(regional.params.length).toBe(2 * 9);
    expect(regional.params.slice(0, 9)).toEqual(["neso", "region:13", "2026-12-12T09:10:00.000Z", "2026-12-12T09:00:00.000Z", "2026-12-12T09:30:00.000Z", "0", "200", null, "low"]);
    expect(queries.some((q) => q.params?.includes("region:15"))).toBe(false);
    const mix = queries.find((q) => q.query.startsWith("INSERT INTO generation_mix") && q.params[1] === "region:13")!;
    expect(mix.params).toEqual(["neso", "region:13", "2026-12-12T09:10:00.000Z", "wind", "73", "neso", "region:13", "2026-12-12T09:10:00.000Z", "gas", "5"]);
  });

  it("upserts the last 24h of history with no lead time, keeping known actuals", async () => {
    const { queries, calls } = fakeServices();
    await authed();
    expect(calls.some((c) => c.url === "https://api.carbonintensity.org.uk/intensity/2026-12-11T09:00Z/2026-12-12T09:10Z")).toBe(true);
    const history = queries.filter((q) => q.query.includes("ON CONFLICT (region, slot_from) WHERE provider = 'neso-history'"));
    expect(history).toHaveLength(2);
    for (const h of history) expect(h.query).toContain("actual = COALESCE(EXCLUDED.actual, forecast_log.actual)");
    const national = history.find((h) => h.params[1] === "national")!;
    // provider, region, fetched_at, slot_from (08:30 slot dropped), slot_to, lead_minutes (NULL), forecast, actual, index
    expect(national.params.slice(0, 9)).toEqual(["neso-history", "national", "2026-12-12T09:10:00.000Z", "2026-12-11T09:00:00.000Z", "2026-12-11T09:30:00.000Z", null, "180", "171", "high"]);
    expect(national.params.length).toBe(2 * 9);
  });

  it("prunes regional fetches older than 3 days, never national", async () => {
    const { queries } = fakeServices();
    await authed();
    const del = queries.find((q) => q.query.startsWith("DELETE FROM forecast_log"))!;
    expect(del.query).toContain("provider IN ('neso', 'neso-portal') AND region <> 'national'");
    expect(del.params).toEqual(["2026-12-09T09:10:00.000Z"]);
  });

  it("the recent-fetch check counts both live sources and ignores history rows", async () => {
    const { queries } = fakeServices();
    await authed();
    expect(queries.find((q) => q.query.includes("max(fetched_at)"))!.query).toContain("provider IN ('neso', 'neso-portal') AND region = $1");
  });

  it("regional and history failures are reported but never block the national forecast", async () => {
    fakeServices({ regionsDown: true, historyDown: true });
    const res = await authed();
    expect(res.status).toBe(200);
    expect(await res.json()).toMatchObject({
      status: "logged",
      inserted: 3,
      regions: 0,
      regional_error: expect.any(String),
      history_written: 0,
      history_error: expect.stringMatching(/national: .*; regional: /),
    });
  }, 15_000);

  it("sends every request, NESO and Neon, with cache: no-store", async () => {
    const { calls } = fakeServices();
    await authed();
    expect(calls.length).toBeGreaterThanOrEqual(12); // recent check, 5 NESO calls, inserts, upserts, prunes
    for (const c of calls) expect(c.init?.cache, `${c.url} would be cached by Next`).toBe("no-store");
  });

  it("skips when a national fetch was logged in the last 20 minutes", async () => {
    const { queries, calls } = fakeServices({ recent: "2026-12-12T09:00:00Z" });
    const res = await authed();
    expect(res.status).toBe(200);
    expect(await res.json()).toMatchObject({ status: "skipped", last_fetched_at: "2026-12-12T09:00:00Z" });
    expect(queries.some((q) => q.query.startsWith("INSERT"))).toBe(false);
    expect(calls.some((c) => c.url.includes("carbonintensity"))).toBe(false);
  });

  it("?force=1 logs even after a recent fetch", async () => {
    const { queries } = fakeServices({ recent: "2026-12-12T09:00:00Z" });
    const res = await authed("?force=1");
    expect((await res.json()).status).toBe("logged");
    expect(queries.some((q) => q.query.includes("max(fetched_at)"))).toBe(false);
  });

  it("both sources down: 200 upstream_unavailable (never 5xx, so cron-job.org keeps the job), nothing written", async () => {
    const { queries } = fakeServices({ nesoDown: true, portal: "down" });
    const res = await authed();
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.status).toBe("upstream_unavailable");
    expect(body.detail).toBe("nothing written; the next scheduled run retries");
    expect(body.error).toMatch(/Carbon Intensity API unavailable: HTTP 503; NESO Data Portal unavailable: HTTP 503/);
    expect(queries.some((q) => q.query.startsWith("INSERT"))).toBe(false);
  }, 15_000);

  it("still logs the forecast when only the generation mix fails", async () => {
    const { queries } = fakeServices({ mixDown: true });
    const res = await authed();
    expect(res.status).toBe(200);
    expect(await res.json()).toMatchObject({ status: "logged", inserted: 3, mix_inserted: 0, mix_error: expect.any(String) });
    expect(queries.some((q) => q.query.startsWith("INSERT INTO generation_mix") && q.params[1] === "national")).toBe(false);
  }, 15_000);
});

describe("real faults are still 5xx", () => {
  it("a database error is 500 with only the error type, never connection details", async () => {
    fakeServices();
    const inner = globalThis.fetch;
    vi.stubGlobal("fetch", vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      if (String(input).includes("neon.tech")) throw new TypeError("fetch failed: ep-test-000000.c-3.eu-west-2.aws.neon.tech");
      return inner(input, init);
    }));
    const res = await authed();
    expect(res.status).toBe(500);
    const text = await res.text();
    expect(JSON.parse(text)).toMatchObject({ status: "failed", error: expect.stringMatching(/^internal error \(/) });
    expect(text).not.toContain("neon.tech");
  });
});

describe("responds before logging (cron-job.org times out at 30 s)", () => {
  const logLines = () => (console.log as unknown as { mock: { calls: unknown[][] } }).mock.calls.map((c) => String(c[0]));

  it("answers 202 straight after auth, before touching NESO or Neon", async () => {
    const { calls } = fakeServices();
    const res = await scheduled();
    expect(res.status).toBe(202);
    expect(await res.json()).toMatchObject({ status: "accepted", force: false });
    expect(calls).toHaveLength(0); // nothing ran yet: the response does not wait for any of it
    expect(background).toHaveLength(1);
  });

  it("does the logging after the response: national first, then the rest", async () => {
    const { queries } = fakeServices();
    await scheduled();
    await background[0]();
    const inserts = queries.filter((q) => q.query.startsWith("INSERT INTO forecast_log"));
    expect(inserts[0].params.slice(0, 2)).toEqual(["neso", "national"]); // step 1 before any regional/history row
    expect(inserts.length).toBeGreaterThan(1);
  });

  it("logs every step with its duration, then the total", async () => {
    fakeServices();
    await scheduled();
    await background[0]();
    const lines = logLines();
    for (const step of ["guard", "national", "mix", "regional", "history", "prune"]) {
      expect(lines.some((l) => new RegExp(`^log-forecast step=${step} ms=\\d+ `).test(l)), step).toBe(true);
    }
    expect(lines.find((l) => l.includes("step=national"))).toMatch(/ok \(source=neso, 3 slots, 3 inserted\)$/);
    expect(lines.at(-1)).toMatch(/^log-forecast done status=logged source=neso total_ms=\d+$/);
  });

  it("keeps the 20-minute guard in the background run", async () => {
    const { queries } = fakeServices({ recent: "2026-12-12T09:00:00Z" });
    expect((await scheduled()).status).toBe(202);
    await background[0]();
    expect(queries.some((q) => q.query.startsWith("INSERT"))).toBe(false);
    expect(logLines().some((l) => /step=guard ms=\d+ skip \(last 2026-12-12T09:00:00Z\)/.test(l))).toBe(true);
    expect(logLines().at(-1)).toMatch(/done status=skipped/);
  });

  it("a failure after the response is logged, never thrown", async () => {
    const { queries } = fakeServices({ nesoDown: true, portal: "down" });
    await scheduled();
    await expect(Promise.resolve(background[0]())).resolves.toBeDefined();
    expect(queries.some((q) => q.query.startsWith("INSERT"))).toBe(false);
    expect(logLines().some((l) => /step=national ms=\d+ failed \(NesoUnavailable\)/.test(l))).toBe(true);
    expect(logLines().at(-1)).toMatch(/done status=upstream_unavailable total_ms=\d+ error="Carbon Intensity API unavailable: HTTP 503; NESO Data Portal unavailable: HTTP 503"/);
  }, 15_000);

  it("never logs the database URL", async () => {
    fakeServices();
    await scheduled();
    await background[0]();
    const all = [...logLines(), ...(console.error as unknown as { mock: { calls: unknown[][] } }).mock.calls.map((c) => String(c[0]))];
    expect(all.some((l) => l.includes("pass@") || l.includes("neon.tech"))).toBe(false);
  });
});

describe("fallback to the NESO Data Portal", () => {
  const apiCalls = (calls: Call[]) => calls.filter((c) => c.url.includes("carbonintensity.org.uk"));
  const portalCalls = (calls: Call[]) => calls.filter((c) => c.url.startsWith("https://api.neso.energy/"));
  const logLines = () => (console.log as unknown as { mock: { calls: unknown[][] } }).mock.calls.map((c) => String(c[0]));

  it("logs the portal forecast as provider neso-portal when the API is down", async () => {
    const { queries, calls } = fakeServices({ nesoDown: true });
    const res = await authed();
    expect(res.status).toBe(200);
    expect(await res.json()).toMatchObject({
      status: "logged",
      source: "neso-portal",
      primary_error: "Carbon Intensity API unavailable: HTTP 503",
      slots: 3, // current slot + 2 ahead; placeholder rows dropped
      inserted: 3,
      mix_inserted: 0,
      mix_error: expect.stringMatching(/^skipped: .*publishes no generation mix/),
      regions: 2, // London and North Scotland; South Wales has no forecast
      regional_mix_inserted: 0,
      history_written: 6, // 2 past slots each: national, London, North Scotland
    });

    const national = queries.find((q) => q.query.startsWith("INSERT INTO forecast_log") && q.params[1] === "national" && q.params[0] === "neso-portal")!;
    expect(national.query).toContain("ON CONFLICT (region, fetched_at, slot_from) DO NOTHING");
    const rows = [0, 1, 2].map((i) => national.params.slice(i * 9, i * 9 + 9));
    expect(rows[0]).toEqual(["neso-portal", "national", "2026-12-12T09:10:00.000Z", "2026-12-12T09:00:00.000Z", "2026-12-12T09:30:00.000Z", "0", "160", null, "moderate"]);
    expect(rows.map((r) => r[5])).toEqual(["0", "20", "50"]);

    const regional = queries.find((q) => q.query.startsWith("INSERT INTO forecast_log") && q.params[0] === "neso-portal" && q.params[1] !== "national")!;
    const regionalRows = Array.from({ length: regional.params.length / 9 }, (_, i) => regional.params.slice(i * 9, i * 9 + 9));
    expect(regionalRows.map((r) => r[1])).toEqual(["region:1", "region:1", "region:1", "region:13", "region:13", "region:13"]);
    // No regional actuals or index on the portal.
    expect(regionalRows[3]).toEqual(["neso-portal", "region:13", "2026-12-12T09:10:00.000Z", "2026-12-12T09:00:00.000Z", "2026-12-12T09:30:00.000Z", "0", "210", null, null]);
    expect(queries.some((q) => q.params?.includes("region:7"))).toBe(false); // South Wales: nothing published

    // History from the same responses: national with actuals, upserted as neso-history.
    const history = queries.filter((q) => q.query.includes("ON CONFLICT (region, slot_from) WHERE provider = 'neso-history'"));
    const natHist = history.find((h) => h.params[1] === "national")!;
    expect(natHist.params.slice(0, 9)).toEqual(["neso-history", "national", "2026-12-12T09:10:00.000Z", "2026-12-12T08:00:00.000Z", "2026-12-12T08:30:00.000Z", null, "158", "168", "moderate"]);
    expect(natHist.params.length).toBe(2 * 9);

    expect(apiCalls(calls).map((c) => c.url)).toEqual(Array(3).fill("https://api.carbonintensity.org.uk/intensity/2026-12-12T09:10Z/fw48h")); // national only, no mix/regional/history
    expect(queries.some((q) => q.query.startsWith("INSERT INTO generation_mix"))).toBe(false);
  }, 15_000);

  it("makes exactly two datastore requests, national then regional, for the last 24h and next 48h", async () => {
    const { calls } = fakeServices({ nesoDown: true });
    await authed();
    const portal = portalCalls(calls);
    expect(portal).toHaveLength(2);
    const bodies = portal.map((c) => JSON.parse(String(c.init?.body)));
    expect(bodies.map((b) => b.resource_id)).toEqual([PORTAL_NATIONAL, PORTAL_REGIONAL]);
    for (const [i, c] of portal.entries()) {
      expect(c.url).toBe("https://api.neso.energy/api/3/action/datastore_search");
      expect(c.init?.method).toBe("POST");
      expect(c.init?.cache).toBe("no-store");
      const dts: string[] = bodies[i].filters.datetime;
      expect(dts).toHaveLength(145);
      expect(dts[0]).toBe("2026-12-11T09:00:00"); // 24h before the current slot
      expect(dts[48]).toBe(CURRENT_SLOT);
      expect(dts.at(-1)).toBe("2026-12-14T09:00:00"); // 48h ahead
    }
  }, 15_000);

  it("rejects placeholder rows: no current forecast on the portal is a failure, nothing written", async () => {
    const { queries } = fakeServices({ nesoDown: true, portal: "empty" });
    const res = await authed();
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(body.status).toBe("upstream_unavailable");
    expect(body.error).toMatch(/NESO Data Portal has no national forecast for the current half-hour/);
    expect(queries.some((q) => q.query.startsWith("INSERT"))).toBe(false);
  }, 15_000);

  it("backs off: after a portal run the API gets one attempt, then the portal is used", async () => {
    const { calls } = fakeServices({ nesoDown: true, lastProvider: "neso-portal" });
    const res = await authed();
    expect(await res.json()).toMatchObject({ status: "logged", source: "neso-portal" });
    expect(apiCalls(calls)).toHaveLength(1);
    expect(logLines().some((l) => /step=national .*source=neso-portal.*backoff: 1 attempt/.test(l))).toBe(true);
  }, 15_000);

  it("backs off during a total outage too: newest fetch older than 45 min, or none", async () => {
    for (const opts of [{ lastAge: 45 }, { lastAge: 3000 }, { lastProvider: null }]) {
      vi.unstubAllGlobals();
      const { calls } = fakeServices({ nesoDown: true, portal: "down", ...opts });
      const res = await authed();
      expect(res.status).toBe(200);
      expect(apiCalls(calls)).toHaveLength(1); // one attempt: the run stays well inside cron-job.org's 30 s
    }
    const { calls } = fakeServices({ nesoDown: true, portal: "down", lastAge: 44 });
    await authed();
    expect(apiCalls(calls)).toHaveLength(3); // last run was fine: normal retries
  }, 30_000);

  it("goes back to the API as soon as it answers, with all its secondary calls", async () => {
    const { calls } = fakeServices({ lastProvider: "neso-portal" });
    const res = await authed();
    expect(await res.json()).toMatchObject({ status: "logged", source: "neso", mix_inserted: 2, regions: 1 });
    expect(portalCalls(calls)).toHaveLength(0);
    expect(apiCalls(calls).length).toBe(5); // national, mix, regional, 2 history
  });

  it("names the source in the Vercel log lines", async () => {
    fakeServices({ nesoDown: true });
    await scheduled();
    await background[0]();
    const lines = logLines();
    expect(lines.find((l) => l.includes("step=national"))).toMatch(
      /ok \(source=neso-portal, 3 slots, 3 inserted\) after Carbon Intensity API failed: Carbon Intensity API unavailable: HTTP 503$/,
    );
    expect(lines.some((l) => /step=mix ms=0 skipped \(Carbon Intensity API down\)/.test(l))).toBe(true);
    expect(lines.some((l) => /step=regional ms=\d+ ok \(source=neso-portal, 2 regions, 6 rows\)/.test(l))).toBe(true);
    expect(lines.at(-1)).toMatch(/^log-forecast done status=logged source=neso-portal total_ms=\d+$/);
  }, 15_000);
});

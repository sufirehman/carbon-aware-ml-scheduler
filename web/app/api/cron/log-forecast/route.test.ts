/**
 * POST /api/cron/log-forecast. NESO and Neon are faked at the fetch level, so these tests see
 * exactly which HTTP requests the route would make, and what it would write.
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
    expect(del.query).toContain("provider = 'neso' AND region <> 'national'");
    expect(del.params).toEqual(["2026-12-09T09:10:00.000Z"]);
  });

  it("the recent-fetch check ignores history rows", async () => {
    const { queries } = fakeServices();
    await authed();
    expect(queries.find((q) => q.query.includes("max(fetched_at)"))!.query).toContain("provider = 'neso' AND region = $1");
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

  it("writes nothing and returns 502 when NESO is down", async () => {
    const { queries } = fakeServices({ nesoDown: true });
    const res = await authed();
    expect(res.status).toBe(502);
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
    expect(lines.find((l) => l.includes("step=national"))).toMatch(/ok \(3 slots, 3 inserted\)/);
    expect(lines.at(-1)).toMatch(/^log-forecast done status=logged total_ms=\d+$/);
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
    const { queries } = fakeServices({ nesoDown: true });
    await scheduled();
    await expect(Promise.resolve(background[0]())).resolves.toBeDefined();
    expect(queries.some((q) => q.query.startsWith("INSERT"))).toBe(false);
    expect(logLines().some((l) => /step=national ms=\d+ failed \(NesoUnavailable\)/.test(l))).toBe(true);
    expect(logLines().at(-1)).toMatch(/done status=failed reason=neso/);
  }, 15_000);

  it("never logs the database URL", async () => {
    fakeServices();
    await scheduled();
    await background[0]();
    const all = [...logLines(), ...(console.error as unknown as { mock: { calls: unknown[][] } }).mock.calls.map((c) => String(c[0]))];
    expect(all.some((l) => l.includes("pass@") || l.includes("neon.tech"))).toBe(false);
  });
});

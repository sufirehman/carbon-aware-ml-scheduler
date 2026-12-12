/**
 * POST /api/cron/log-forecast. NESO and Neon are faked at the fetch level, so these tests see
 * exactly which HTTP requests the route would make, and what it would write.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("server-only", () => ({}));

import { POST } from "./route";

const SECRET = "test-secret-0123456789abcdef";
const DB_URL = "postgresql://user:pass@ep-test-000000.c-3.eu-west-2.aws.neon.tech/neondb?sslmode=require";
const NOW = new Date("2026-12-12T09:10:30Z"); // fetched_at floors to 09:10:00

type Call = { url: string; init?: RequestInit };

interface FakeOptions {
  recent?: string | null; // max(fetched_at) within the window, or null
  nesoDown?: boolean;
  mixDown?: boolean;
}

/** Fakes NESO (forecast + generation) and Neon's HTTP query endpoint; records every call. */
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
    if (url.includes("carbonintensity.org.uk/intensity/")) {
      if (opts.nesoDown) return json({ error: "down" }, 503);
      return json({
        data: [0, 1, 2].map((i) => {
          const from = new Date(Date.UTC(2026, 11, 12, 9, 0) + i * 1800_000);
          const to = new Date(from.getTime() + 1800_000);
          const fmt = (d: Date) => d.toISOString().slice(0, 16) + "Z";
          return { from: fmt(from), to: fmt(to), intensity: { forecast: 150 - i, actual: i === 0 ? 149 : null, index: "moderate" } };
        }),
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
    throw new Error(`unexpected request ${url}`);
  });
  vi.stubGlobal("fetch", fetchMock);
  return { calls, queries };
}

const post = (headers: Record<string, string> = {}, query = "") =>
  POST(new Request(`https://caml-tc.example/api/cron/log-forecast${query}`, { method: "POST", headers }));
const authed = (query = "") => post({ authorization: `Bearer ${SECRET}` }, query);

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(NOW);
  vi.stubEnv("CRON_SECRET", SECRET);
  vi.stubEnv("DATABASE_URL", DB_URL);
  vi.spyOn(console, "error").mockImplementation(() => {});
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
    });

    const forecast = queries.find((q) => q.query.startsWith("INSERT INTO forecast_log"))!;
    expect(forecast.query).toContain("ON CONFLICT (region, fetched_at, slot_from) DO NOTHING");
    const rows = [0, 1, 2].map((i) => forecast.params.slice(i * 9, i * 9 + 9));
    // provider, region, fetched_at (floored to the minute), slot_from, slot_to, lead_minutes, forecast, actual, index.
    // The driver sends parameters as text (Postgres text protocol), so numbers arrive as strings.
    expect(rows[0]).toEqual(["neso", "national", "2026-12-12T09:10:00.000Z", "2026-12-12T09:00:00.000Z", "2026-12-12T09:30:00.000Z", "0", "150", "149", "moderate"]);
    expect(rows.map((r) => r[5])).toEqual(["0", "20", "50"]); // lead minutes, floored at 0 for the current slot
    expect(rows[1][7]).toBeNull(); // no actual yet

    const mix = queries.find((q) => q.query.startsWith("INSERT INTO generation_mix"))!;
    expect(mix.query).toContain("ON CONFLICT (region, fetched_at, fuel) DO NOTHING");
    expect(mix.params).toEqual(["neso", "national", "2026-12-12T09:10:00.000Z", "wind", "41.5", "neso", "national", "2026-12-12T09:10:00.000Z", "gas", "22"]);
  });

  it("requests NESO from the floored fetch time", async () => {
    const { calls } = fakeServices();
    await authed();
    expect(calls.some((c) => c.url === "https://api.carbonintensity.org.uk/intensity/2026-12-12T09:10Z/fw48h")).toBe(true);
  });

  it("sends every request, NESO and Neon, with cache: no-store", async () => {
    const { calls } = fakeServices();
    await authed();
    expect(calls.length).toBeGreaterThanOrEqual(5); // recent check, NESO x2, two inserts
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
    expect(queries.some((q) => q.query.startsWith("INSERT INTO generation_mix"))).toBe(false);
  }, 15_000);
});

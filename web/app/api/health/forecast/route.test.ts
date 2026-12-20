/** GET /api/health/forecast, with Neon faked at the fetch level. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("server-only", () => ({}));
vi.mock("next/server", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/server")>()),
  connection: async () => {},
}));

import { GET } from "./route";

const DB_URL = "postgresql://user:pass@ep-test-000000.c-3.eu-west-2.aws.neon.tech/neondb?sslmode=require";

/** Neon answers the age query with `age` (minutes) and the newest fetch's provider, or fails. */
function fakeNeon(age: string | null, fail = false, provider: string | null = age == null ? null : "neso") {
  const queries: string[] = [];
  const fetchMock = vi.fn(async (_u: string | URL | Request, init?: RequestInit) => {
    const { query } = JSON.parse(String(init?.body)) as { query: string };
    queries.push(query);
    if (fail) throw new TypeError("fetch failed: could not reach ep-test-000000.c-3.eu-west-2.aws.neon.tech");
    return new Response(
      JSON.stringify({
        fields: [{ name: "age", dataTypeID: 23, format: "text" }, { name: "provider", dataTypeID: 25, format: "text" }],
        rows: age == null ? [] : [[age, provider]],
        command: "SELECT",
        rowCount: age == null ? 0 : 1,
        rowAsArray: true,
      }),
      { headers: { "content-type": "application/json" } },
    );
  });
  vi.stubGlobal("fetch", fetchMock);
  return { queries, fetchMock };
}

beforeEach(() => {
  vi.stubEnv("DATABASE_URL", DB_URL);
  vi.spyOn(console, "error").mockImplementation(() => {});
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("GET /api/health/forecast", () => {
  it.each([
    ["0", 200, "ok"],
    ["31", 200, "ok"], // one missed run
    ["74", 200, "ok"],
    ["75", 200, "degraded"], // two missed runs: an outage the logger rides out, no alert
    ["300", 200, "degraded"],
    ["1439", 200, "degraded"],
    ["1440", 503, "stale"], // a day without a fresh forecast: alert
    ["11419", 503, "stale"],
  ])("age %s min -> %i %s", async (age, code, status) => {
    fakeNeon(age);
    const res = await GET();
    expect(res.status).toBe(code);
    expect(await res.json()).toEqual({ status, age_minutes: Number(age), alert_after_minutes: 1440, source: "neso" });
    expect(res.headers.get("cache-control")).toBe("no-store");
  });

  it("returns only the age and source: no forecast data", async () => {
    fakeNeon("12");
    expect(Object.keys(await (await GET()).json()).sort()).toEqual(["age_minutes", "alert_after_minutes", "source", "status"]);
  });

  it("a portal fallback fetch keeps it healthy and says so", async () => {
    fakeNeon("20", false, "neso-portal");
    const res = await GET();
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ status: "ok", age_minutes: 20, alert_after_minutes: 1440, source: "neso-portal" });
  });

  it("counts only live national fetches from either source, measured by the database clock", async () => {
    const { queries } = fakeNeon("5");
    await GET();
    expect(queries).toHaveLength(1);
    expect(queries[0]).toContain("provider IN ('neso', 'neso-portal') AND region = 'national'"); // not history top-ups
    expect(queries[0]).toContain("now() - fetched_at");
    expect(queries[0]).toContain("ORDER BY fetched_at DESC LIMIT 1");
  });

  it("an empty log is stale", async () => {
    fakeNeon(null);
    const res = await GET();
    expect(res.status).toBe(503);
    expect(await res.json()).toEqual({ status: "stale", age_minutes: null, alert_after_minutes: 1440, source: null });
  });

  it("database down or not configured: 503 with no details", async () => {
    fakeNeon(null, true);
    const res = await GET();
    expect(res.status).toBe(503);
    const text = await res.text();
    expect(JSON.parse(text)).toEqual({ status: "unavailable", age_minutes: null, alert_after_minutes: 1440, source: null });
    expect(text).not.toContain("neon.tech");

    vi.stubEnv("DATABASE_URL", "");
    expect((await GET()).status).toBe(503);
  });

  it("sends the query with cache: no-store", async () => {
    const { fetchMock } = fakeNeon("5");
    await GET();
    expect(fetchMock.mock.calls[0][1]?.cache).toBe("no-store");
  });
});

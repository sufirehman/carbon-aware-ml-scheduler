/** GET /api/health/forecast, with Neon faked at the fetch level. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("server-only", () => ({}));
vi.mock("next/server", async (importOriginal) => ({
  ...(await importOriginal<typeof import("next/server")>()),
  connection: async () => {},
}));

import { GET } from "./route";

const DB_URL = "postgresql://user:pass@ep-test-000000.c-3.eu-west-2.aws.neon.tech/neondb?sslmode=require";

/** Neon answers the age query with `age` (minutes), or fails. */
function fakeNeon(age: string | null, fail = false) {
  const queries: string[] = [];
  const fetchMock = vi.fn(async (_u: string | URL | Request, init?: RequestInit) => {
    const { query } = JSON.parse(String(init?.body)) as { query: string };
    queries.push(query);
    if (fail) throw new TypeError("fetch failed: could not reach ep-test-000000.c-3.eu-west-2.aws.neon.tech");
    return new Response(
      JSON.stringify({ fields: [{ name: "age", dataTypeID: 23, format: "text" }], rows: [[age]], command: "SELECT", rowCount: 1, rowAsArray: true }),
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
    ["75", 503, "stale"], // two missed runs
    ["300", 503, "stale"],
  ])("age %s min -> %i %s", async (age, code, status) => {
    fakeNeon(age);
    const res = await GET();
    expect(res.status).toBe(code);
    expect(await res.json()).toEqual({ status, age_minutes: Number(age), max_age_minutes: 75 });
    expect(res.headers.get("cache-control")).toBe("no-store");
  });

  it("returns only the age: no forecast data", async () => {
    fakeNeon("12");
    expect(Object.keys(await (await GET()).json()).sort()).toEqual(["age_minutes", "max_age_minutes", "status"]);
  });

  it("counts only live national fetches, measured by the database clock", async () => {
    const { queries } = fakeNeon("5");
    await GET();
    expect(queries).toHaveLength(1);
    expect(queries[0]).toContain("provider = 'neso' AND region = 'national'"); // not history top-ups
    expect(queries[0]).toContain("now() - max(fetched_at)");
  });

  it("an empty log is stale", async () => {
    fakeNeon(null);
    const res = await GET();
    expect(res.status).toBe(503);
    expect(await res.json()).toEqual({ status: "stale", age_minutes: null, max_age_minutes: 75 });
  });

  it("database down or not configured: 503 with no details", async () => {
    fakeNeon(null, true);
    const res = await GET();
    expect(res.status).toBe(503);
    const text = await res.text();
    expect(JSON.parse(text)).toEqual({ status: "unavailable", age_minutes: null, max_age_minutes: 75 });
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

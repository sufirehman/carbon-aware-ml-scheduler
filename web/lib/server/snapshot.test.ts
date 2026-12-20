/**
 * /api/snapshot data loader. The key guard: every Neon query must bypass Next's fetch cache.
 * The driver speaks HTTP through fetch; without cache: "no-store", Next caches those responses
 * (15 min by default, persisting across builds and deployments) underneath loadSnapshot's own
 * 5-minute lifetime, and the page silently serves an old forecast. This happened once.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import bundled from "@/public/snapshot-fallback.json";

const { cacheLife } = vi.hoisted(() => ({ cacheLife: vi.fn() }));
vi.mock("server-only", () => ({}));
vi.mock("next/cache", () => ({ cacheLife }));

import { loadSnapshot } from "./snapshot";

const NOW = new Date("2026-12-11T13:10:00Z");
const FAKE_URL = "postgresql://user:pass@ep-test-000000.c-3.eu-west-2.aws.neon.tech/neondb?sslmode=require";

/** A Neon HTTP response in the driver's wire format (array mode), as captured from a real query. */
function neonResponse(fields: [string, number][], rows: (string | null)[][]) {
  return new Response(
    JSON.stringify({
      fields: fields.map(([name, dataTypeID]) => ({ name, dataTypeID, format: "text" })),
      rows,
      command: "SELECT",
      rowCount: rows.length,
      rowAsArray: true,
    }),
    { status: 200, headers: { "content-type": "application/json" } },
  );
}

const TEXT = 25;
const FLOAT8 = 701;

function fakeNeon(provider = "neso") {
  return vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
    const { query } = JSON.parse(String(init?.body)) as { query: string };
    if (query.includes("percentile_cont")) {
      return neonResponse([["low", FLOAT8], ["high", FLOAT8], ["n", FLOAT8]], [["-0.07021", "0.12198", "2669"]]);
    }
    if (query.includes("FROM forecast_log")) {
      const slots = [0, 1, 2, 3].map((i) => {
        const from = new Date(Date.UTC(2026, 11, 11, 13, 0) + i * 1800_000);
        return [from.toISOString().replace(".000", ""), new Date(from.getTime() + 1800_000).toISOString().replace(".000", "")];
      });
      return neonResponse(
        [["slot_from", TEXT], ["slot_to", TEXT], ["forecast", FLOAT8], ["actual", FLOAT8], ["intensity_index", TEXT], ["fetched_at", TEXT], ["provider", TEXT]],
        slots.map(([from, to], i) => [from, to, String(180 - i * 10), null, "high", "2026-12-11T13:05:00Z", provider]),
      );
    }
    if (query.includes("FROM generation_mix")) {
      return neonResponse([["fuel", TEXT], ["percent", FLOAT8]], [["wind", "40.5"], ["gas", "30"]]);
    }
    throw new Error(`unexpected query: ${query}`);
  });
}

beforeEach(() => {
  vi.useFakeTimers({ toFake: ["Date"] });
  vi.setSystemTime(NOW);
  cacheLife.mockClear();
  vi.spyOn(console, "warn").mockImplementation(() => {});
});

afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("loadSnapshot from Neon", () => {
  it("sends every Neon query with cache: no-store, so Next never caches query results", async () => {
    const fetchMock = fakeNeon();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubEnv("DATABASE_URL", FAKE_URL);

    await loadSnapshot();

    expect(fetchMock).toHaveBeenCalledTimes(3); // forecast + generation mix + error band
    for (const [, init] of fetchMock.mock.calls) {
      expect(init?.cache, "a Neon query would be cached by Next's fetch cache").toBe("no-store");
    }
  });

  it("reads only live fetches (either source), never history rows stamped 'now'", async () => {
    const fetchMock = fakeNeon();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubEnv("DATABASE_URL", FAKE_URL);
    await loadSnapshot();
    const forecastQuery = fetchMock.mock.calls
      .map(([, init]) => (JSON.parse(String(init?.body)) as { query: string }).query)
      .find((q) => q.includes("FROM forecast_log"))!;
    expect(forecastQuery.match(/provider IN \('neso', 'neso-portal'\)/g)).toHaveLength(2); // outer query and the max() subquery
  });

  it("returns the latest logged forecast and mix, cached for 5 minutes", async () => {
    vi.stubGlobal("fetch", fakeNeon());
    vi.stubEnv("DATABASE_URL", FAKE_URL);

    const snap = await loadSnapshot();

    expect(snap.source).toBe("live");
    expect(snap.fetched_at).toBe("2026-12-11T13:05:00Z");
    expect(snap.slots.map((s) => s.from)).toEqual([
      "2026-12-11T13:00:00Z",
      "2026-12-11T13:30:00Z",
      "2026-12-11T14:00:00Z",
      "2026-12-11T14:30:00Z",
    ]);
    expect(snap.current).toMatchObject({ intensity: 180, kind: "forecast" });
    expect(snap.generation_mix).toEqual({ wind: 40.5, gas: 30 });
    expect(snap.signal).toBe("Average carbon intensity (NESO)");
    expect(snap.detail).toBe("logged NESO forecast · fetched 13:05 UTC");
    expect(snap.region).toBe("GB (national)");
    expect(snap.band).toMatchObject({ low: -0.0702, high: 0.122, n: 2669, weeks: 8 });
    expect(snap.band?.label).toContain("short-lead error and likely understates uncertainty 24-48h ahead");
    expect(snap.band?.label).not.toContain("regional");
    expect(cacheLife).toHaveBeenCalledWith(expect.objectContaining({ revalidate: 300 }));
  });

  it("falls back to the logged national forecast, labelled, when a region has no rows yet", async () => {
    const inner = fakeNeon();
    const fetchMock = vi.fn(async (u: string | URL | Request, init?: RequestInit) => {
      const { query, params } = JSON.parse(String(init?.body)) as { query: string; params: unknown[] };
      if (query.includes("FROM forecast_log") && !query.includes("percentile") && params[0] === "region:13") {
        return neonResponse([["slot_from", TEXT], ["slot_to", TEXT], ["forecast", FLOAT8], ["actual", FLOAT8], ["intensity_index", TEXT], ["fetched_at", TEXT], ["provider", TEXT]], []);
      }
      return inner(u, init);
    });
    vi.stubGlobal("fetch", fetchMock);
    vi.stubEnv("DATABASE_URL", FAKE_URL);
    const snap = await loadSnapshot(13);
    expect(snap.source).toBe("live");
    expect(snap.region).toBe("GB (national)");
    expect(snap.fetched_at).toBe("2026-12-11T13:05:00Z"); // the logged national row, not the bundled snapshot
    expect(snap.detail).toContain("national data: London not logged yet");
  });

  it("reads a region's own forecast and mix, and notes the national error profile", async () => {
    const fetchMock = fakeNeon();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubEnv("DATABASE_URL", FAKE_URL);
    const snap = await loadSnapshot(13);
    expect(snap.region).toBe("London");
    const bodies = fetchMock.mock.calls.map(([, init]) => JSON.parse(String(init?.body)) as { query: string; params: unknown[] });
    expect(bodies.find((b) => b.query.includes("FROM forecast_log") && !b.query.includes("percentile"))!.params).toEqual(["region:13"]);
    expect(bodies.find((b) => b.query.includes("FROM generation_mix"))!.params).toEqual(["region:13", "2026-12-11T13:05:00Z"]);
    expect(snap.band?.label).toContain("National error profile applied");
  });

  it("only serves the mix logged with this forecast (same fetch time), never an older one", async () => {
    const fetchMock = fakeNeon();
    vi.stubGlobal("fetch", fetchMock);
    vi.stubEnv("DATABASE_URL", FAKE_URL);
    await loadSnapshot();
    const mix = fetchMock.mock.calls
      .map(([, init]) => JSON.parse(String(init?.body)) as { query: string; params: unknown[] })
      .find((b) => b.query.includes("FROM generation_mix"))!;
    expect(mix.query).toContain("fetched_at = $2::timestamptz");
    expect(mix.params).toEqual(["national", "2026-12-11T13:05:00Z"]);
  });

  it("labels a forecast logged from the NESO Data Portal", async () => {
    vi.stubGlobal("fetch", fakeNeon("neso-portal"));
    vi.stubEnv("DATABASE_URL", FAKE_URL);
    const snap = await loadSnapshot();
    expect(snap.source).toBe("live");
    expect(snap.signal).toBe("Average carbon intensity (NESO Data Portal)");
    expect(snap.detail).toBe("logged NESO forecast from the NESO Data Portal (Carbon Intensity API unavailable) · fetched 13:05 UTC");
    expect(snap.slots).toHaveLength(4);
  });
});

describe("loadSnapshot fallback", () => {
  it("serves the bundled snapshot with its real timestamps, labelled cached, when the database is down", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Promise.reject(new TypeError("fetch failed"))));
    vi.stubEnv("DATABASE_URL", FAKE_URL);

    const snap = await loadSnapshot();

    expect(snap.source).toBe("cached");
    expect(snap.fetched_at).toBe(bundled.fetched_at);
    const original = new Set(bundled.slots.map((s) => `${s.from}|${s.to}`));
    expect(snap.slots.length).toBeGreaterThan(0);
    for (const s of snap.slots) expect(original.has(`${s.from}|${s.to}`), "slot was time-shifted").toBe(true);
    expect(cacheLife).toHaveBeenCalledWith("seconds"); // retry the database soon
  });

  it("returns no slots once the bundled snapshot has expired (never shifts it to look current)", async () => {
    vi.setSystemTime(new Date("2026-12-20T09:00:00Z"));
    vi.stubEnv("DATABASE_URL", "");

    const snap = await loadSnapshot();

    expect(snap.source).toBe("cached");
    expect(snap.band).toBeNull();
    expect(snap.slots).toEqual([]);
    expect(snap.current).toBeNull();
    expect(snap.fetched_at).toBe(bundled.fetched_at);
  });
});

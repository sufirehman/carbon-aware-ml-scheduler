import { describe, expect, it } from "vitest";
import { bandOf, bestTimes } from "./grid-math";

const T0 = Date.parse("2026-12-11T11:00:00Z");
const NOW = Date.parse("2026-12-11T11:10:00Z");
const slots = (vals: number[]) =>
  vals.map((v, i) => ({
    from: new Date(T0 + i * 1800_000).toISOString(),
    to: new Date(T0 + (i + 1) * 1800_000).toISOString(),
    forecast: v,
    actual: null,
    index: null,
  }));

describe("bestTimes (same as camltc.grid.best_times)", () => {
  it("ranks non-overlapping blocks, cleanest first", () => {
    const out = bestTimes(slots([300, 100, 100, 300, 300, 50, 60, 300, 300, 300, 200, 200]), 1, NOW);
    expect(out.map((b) => b.avg)).toEqual([55, 100, 200]);
    expect(out.map((b) => b.rank)).toEqual([1, 2, 3]);
    for (let i = 0; i < out.length; i++)
      for (let j = i + 1; j < out.length; j++) expect(out[i].end <= out[j].start || out[j].end <= out[i].start).toBe(true);
  });

  it("starts no earlier than now and returns nothing when the forecast is too short", () => {
    expect(bestTimes(slots([10, 500, 500]), 1, NOW)[0].start).toBe(NOW);
    expect(bestTimes(slots([100, 100]), 4, NOW)).toEqual([]);
  });
});

describe("bandOf", () => {
  it("scales by the relative error and never goes below zero", () => {
    const [lo, hi] = bandOf(200, { low: -0.1, high: 0.12 });
    expect(lo).toBeCloseTo(180);
    expect(hi).toBeCloseTo(224);
    expect(bandOf(10, { low: -1.5, high: 0.1 })[0]).toBe(0);
  });
});

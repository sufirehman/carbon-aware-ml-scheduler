import { describe, expect, it } from "vitest";
import { agileCost, agileMonthly, costPence, fixedCost, fixedMonthly, fmtPounds, MONTH_DAYS, totalKw, type PriceSlot } from "./calculator";
import { DEFAULT_FORM, formError, formFromQuery, queryFromForm } from "./calculator-form";

const T0 = Date.parse("2026-12-14T12:00:00Z");
const H = 3_600_000;

/** Half-hourly slots from T0 with the given prices (p/kWh). */
function slots(prices: number[], start = T0): PriceSlot[] {
  return prices.map((price, i) => ({
    from: new Date(start + (i * H) / 2).toISOString(),
    to: new Date(start + ((i + 1) * H) / 2).toISOString(),
    price,
  }));
}

const job = { gpuWatts: 450, count: 2, hostWatts: 100, hours: 1 }; // 1 kW

describe("energy", () => {
  it("adds every GPU's rated power and one host overhead", () => {
    expect(totalKw(job)).toBe(1);
    expect(fixedCost({ ...job, hours: 3 }, 25)).toEqual({ kwh: 3, pence: 75 });
    expect(fixedMonthly(1, 2, 25)).toEqual({ kwhPerDay: 2, pence: 2 * 25 * MONTH_DAYS });
  });
});

describe("costPence", () => {
  it("integrates power over the half-hourly prices, including part slots", () => {
    const s = slots([10, 20, 30, 40]);
    expect(costPence(s, 1, T0, 1)).toBeCloseTo(15); // 0.5 kWh at 10 + 0.5 kWh at 20
    expect(costPence(s, 1, T0 + H / 4, 1)).toBeCloseTo(2.5 + 10 + 7.5);
    expect(costPence(s, 2, T0, 0.5)).toBeCloseTo(10);
  });

  it("is null when the job runs past the published prices or into a gap", () => {
    expect(costPence(slots([10, 20]), 1, T0, 1.5)).toBeNull();
    const gap = [...slots([10]), ...slots([10], T0 + H)];
    expect(costPence(gap, 1, T0, 1.5)).toBeNull();
    expect(costPence(slots([10]), 1, T0 - H, 0.5)).toBeNull();
  });

  it("handles negative prices (Agile can pay you)", () => {
    expect(costPence(slots([-4, -4]), 1, T0, 1)).toBeCloseTo(-4);
  });
});

describe("agileCost", () => {
  const prices = slots([30, 30, 5, 5, 30, 30, 30, 30]); // 4h published, cheap 13:00-14:00

  it("compares starting now with the cheapest start before the deadline", () => {
    const r = agileCost(prices, job, T0, 4);
    expect(r.now?.pence).toBeCloseTo(30);
    expect(r.cheapest?.start).toBe(T0 + H);
    expect(r.cheapest?.pence).toBeCloseTo(5);
    expect(r.cheapest?.avgPrice).toBeCloseTo(5);
    expect(r.savedPence).toBeCloseTo(25);
    expect(r.deadlineCapped).toBe(false);
  });

  it("never finds a window that ends after the deadline", () => {
    const r = agileCost(prices, job, T0, 1.5);
    expect(r.cheapest!.end).toBeLessThanOrEqual(T0 + 1.5 * H);
    expect(r.cheapest?.pence).toBeCloseTo(17.5); // 12:30-13:30
  });

  it("savings are against run now, so they are never negative", () => {
    const r = agileCost(slots([1, 1, 50, 50]), job, T0, 2);
    expect(r.cheapest?.start).toBe(T0);
    expect(r.savedPence).toBe(0);
  });

  it("starts 'now' mid-slot and tries the half-hours after it", () => {
    const now = T0 + 10 * 60_000;
    const r = agileCost(prices, job, now, 4);
    expect(r.now?.start).toBe(now);
    expect(r.cheapest?.start).toBe(T0 + H);
  });

  it("caps the deadline at the end of published prices and says so", () => {
    const r = agileCost(prices, job, T0, 24);
    expect(r.deadlineCapped).toBe(true);
    expect(r.deadline).toBe(T0 + 4 * H);
    expect(r.publishedUntil).toBe(T0 + 4 * H);
  });

  it("returns no prices rather than guessing when the job outlasts publication", () => {
    const r = agileCost(prices, { ...job, hours: 6 }, T0, 24);
    expect(r.now).toBeNull();
    expect(r.cheapest).toBeNull();
    expect(r.savedPence).toBeNull();
  });
});

describe("agileMonthly", () => {
  it("prices N hours a day at the mean published price and at the cheapest N-hour window", () => {
    const m = agileMonthly(slots([30, 30, 5, 5, 30, 30, 30, 30]), 1, 1, T0)!;
    expect(m.basisHours).toBe(4);
    expect(m.kwhPerDay).toBe(1);
    expect(m.anyTimePence).toBeCloseTo(23.75 * MONTH_DAYS);
    expect(m.cheapestPence).toBeCloseTo(5 * MONTH_DAYS);
    expect(m.cheapestWindow?.start).toBe(T0 + H);
  });

  it("has no cheapest window when the daily hours exceed what is published", () => {
    const m = agileMonthly(slots([10, 10]), 1, 4, T0)!;
    expect(m.cheapestPence).toBeNull();
    expect(m.anyTimePence).toBeCloseTo(40 * MONTH_DAYS);
  });

  it("ignores prices before now", () => {
    const m = agileMonthly(slots([100, 10, 10]), 1, 0.5, T0 + H / 2)!;
    expect(m.anyTimePence).toBeCloseTo(5 * MONTH_DAYS);
  });

  it("is null without prices", () => {
    expect(agileMonthly([], 1, 4, T0)).toBeNull();
  });
});

describe("fmtPounds", () => {
  it("rounds to the penny and keeps the sign", () => {
    expect(fmtPounds(1234.5)).toBe("£12.35");
    expect(fmtPounds(-40)).toBe("−£0.40");
    expect(fmtPounds(0)).toBe("£0.00");
  });
});

describe("calculator form", () => {
  it("round-trips through the URL", () => {
    const f = { ...DEFAULT_FORM, gpu: "rtx5090", count: 2, watts: 400, tariff: "fixed" as const, fixedP: 24.5, hoursPerDay: 6 };
    expect(formFromQuery(new URLSearchParams(queryFromForm(f)))).toEqual(f);
  });

  it("falls back to defaults on junk", () => {
    const f = formFromQuery(new URLSearchParams("gpu=<script>&n=-3&h=abc&region=99&tariff=x&w=0&p=-1"));
    expect(f).toEqual(DEFAULT_FORM);
  });

  it("drops the fixed rate from Agile links", () => {
    expect(queryFromForm({ ...DEFAULT_FORM, fixedP: 20 })).not.toContain("p=");
  });

  it("explains the first problem", () => {
    expect(formError(DEFAULT_FORM)).toBeNull();
    expect(formError({ ...DEFAULT_FORM, hours: 10, within: 4 })).toMatch(/Deadline/);
    expect(formError({ ...DEFAULT_FORM, tariff: "fixed", fixedP: null })).toMatch(/p\/kWh/);
  });
});

import { describe, expect, it } from "vitest";
import {
  agileCost,
  costPence,
  fixedCost,
  fixedMonthly,
  fmtPounds,
  historyMonthly,
  limitedKw,
  MONTH_DAYS,
  nextDayPending,
  totalKw,
  type PriceSlot,
} from "./calculator";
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

/** A whole UK day of half-hourly prices from `midnight` (UTC ms of local midnight). */
function day(midnight: number, price: (slot: number) => number, n = 48): PriceSlot[] {
  return slots(Array.from({ length: n }, (_, i) => price(i)), midnight);
}

describe("historyMonthly", () => {
  // Winter: UK midnight is UTC midnight. Cheap 02:00-04:00 (slots 4-7) at 5p, else 25p.
  const d1 = Date.parse("2026-12-01T00:00:00Z");
  const D = 24 * H;
  const cheapNight = (i: number) => (i >= 4 && i < 8 ? 5 : 25);

  it("compares each day's cheapest N-hour block with that day's average, scaled to a month and a year", () => {
    const m = historyMonthly([...day(d1, cheapNight), ...day(d1 + D, cheapNight)], 1, 2)!;
    expect(m.days).toHaveLength(2);
    expect(m.first).toBe("2026-12-01");
    expect(m.last).toBe("2026-12-02");
    const avg = (4 * 5 + 44 * 25) / 48; // time-weighted day average, p/kWh
    expect(m.days[0].avgPence).toBeCloseTo(2 * avg);
    expect(m.days[0].cheapestPence).toBeCloseTo(10);
    expect(m.days[0].cheapest.start).toBe(d1 + 2 * H);
    expect(m.monthDiffPence).toBeCloseTo((2 * avg - 10) * MONTH_DAYS);
    expect(m.yearDiffPence).toBeCloseTo((2 * avg - 10) * 365);
    expect(m.avgMonthPence - m.cheapestMonthPence).toBeCloseTo(m.monthDiffPence);
  });

  it("skips incomplete days and days with gaps", () => {
    const partial = day(d1, cheapNight, 40);
    const gappy = day(d1 + D, cheapNight).filter((_, i) => i !== 20);
    const whole = day(d1 + 2 * D, cheapNight);
    const m = historyMonthly([...partial, ...gappy, ...whole], 1, 2)!;
    expect(m.days.map((d) => d.date)).toEqual(["2026-12-03"]);
  });

  it("uses UK days, including 23-hour clock-change days", () => {
    // Sun 29 Mar 2026: clocks go forward, UK midnight is 00:00Z, the day is 23 hours (46 slots).
    const m = historyMonthly(day(Date.parse("2026-03-29T00:00:00Z"), () => 20, 46), 1, 1)!;
    expect(m.days).toHaveLength(1);
    // Summer: UK midnight is 23:00Z the day before.
    const summer = historyMonthly(day(Date.parse("2026-06-30T23:00:00Z"), () => 20), 1, 1)!;
    expect(summer.days[0].date).toBe("2026-07-01");
  });

  it("is null with no complete day", () => {
    expect(historyMonthly(day(d1, cheapNight, 10), 1, 2)).toBeNull();
    expect(historyMonthly([], 1, 2)).toBeNull();
  });
});

describe("nextDayPending", () => {
  it("is true while published prices end on today's UK date", () => {
    const now = Date.parse("2026-12-14T10:00:00Z");
    expect(nextDayPending(Date.parse("2026-12-14T23:00:00Z"), now)).toBe(true);
    expect(nextDayPending(Date.parse("2026-12-15T23:00:00Z"), now)).toBe(false);
    // Summer: 23:00 UK is 22:00Z.
    expect(nextDayPending(Date.parse("2026-07-01T22:00:00Z"), Date.parse("2026-07-01T09:00:00Z"))).toBe(true);
  });
});

describe("limitedKw", () => {
  it("caps the GPUs only; the host is unchanged", () => {
    expect(limitedKw(job, 70)).toBeCloseTo((900 * 0.7 + 100) / 1000);
    expect(limitedKw(job, 100)).toBe(totalKw(job));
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
    const f = { ...DEFAULT_FORM, gpu: "rtx5090", count: 2, watts: 400, tariff: "fixed" as const, fixedP: 24.5, hoursPerDay: 6, limitPct: 70 };
    expect(formFromQuery(new URLSearchParams(queryFromForm(f)))).toEqual(f);
  });

  it("falls back to defaults on junk", () => {
    const f = formFromQuery(new URLSearchParams("gpu=<script>&n=-3&h=abc&region=99&tariff=x&w=0&p=-1&limit=150"));
    expect(f).toEqual(DEFAULT_FORM);
  });

  it("drops the fixed rate from Agile links", () => {
    expect(queryFromForm({ ...DEFAULT_FORM, fixedP: 20 })).not.toContain("p=");
  });

  it("explains the first problem", () => {
    expect(formError(DEFAULT_FORM)).toBeNull();
    expect(formError({ ...DEFAULT_FORM, hours: 10, within: 4 })).toMatch(/Deadline/);
    expect(formError({ ...DEFAULT_FORM, tariff: "fixed", fixedP: null })).toMatch(/p\/kWh/);
    expect(formError({ ...DEFAULT_FORM, limitPct: 5 })).toMatch(/Power limit/);
  });
});

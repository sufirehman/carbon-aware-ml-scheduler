/**
 * GPU cost calculator: pure functions, shared by the /calculator page and its tests.
 *
 * Energy is estimated: GPU rated board power x count + host overhead per machine, drawn
 * flat for the whole job (the same basis as the planner). Cost is that power integrated
 * over the tariff's half-hourly unit rates, in pence. Standing charges are left out:
 * they are paid whether the GPU runs or not.
 */

export type PriceSlot = { from: string; to: string; price: number };

const HOUR = 3_600_000;
const SLOT = HOUR / 2;
/** The monthly estimate is per 30 days, stated on screen. */
export const MONTH_DAYS = 30;

export type CalcInput = {
  gpuWatts: number;
  count: number;
  hostWatts: number;
  hours: number;
};

/** Total draw in kW: every GPU at its rated power, plus one host overhead (one machine). */
export const totalKw = (i: Pick<CalcInput, "gpuWatts" | "count" | "hostWatts">) => (i.gpuWatts * i.count + i.hostWatts) / 1000;

export const jobKwh = (i: CalcInput) => totalKw(i) * i.hours;

type Step = { from: number; to: number; price: number };

function steps(slots: PriceSlot[]): Step[] {
  return slots
    .map((s) => ({ from: Date.parse(s.from), to: Date.parse(s.to), price: s.price }))
    .filter((s) => Number.isFinite(s.from) && Number.isFinite(s.to) && s.to > s.from)
    .sort((a, b) => a.from - b.from);
}

/** End of the unbroken run of published prices that starts at or before `start`, or null. */
function coveredUntil(st: Step[], start: number): number | null {
  let i = st.findIndex((s) => s.from <= start && start < s.to);
  if (i < 0) return null;
  let end = st[i].to;
  while (i + 1 < st.length && st[i + 1].from === end) end = st[++i].to;
  return end;
}

/** Pence for `kw` drawn from `start` for `hours`, or null if any of it falls outside published prices. */
function costOn(st: Step[], kw: number, start: number, hours: number): number | null {
  const end = start + hours * HOUR;
  const until = coveredUntil(st, start);
  if (until == null || until < end) return null;
  let pence = 0;
  for (const s of st) {
    const a = Math.max(s.from, start);
    const b = Math.min(s.to, end);
    if (b > a) pence += (kw * (b - a) * s.price) / HOUR;
  }
  return pence;
}

export function costPence(slots: PriceSlot[], kw: number, start: number, hours: number): number | null {
  return costOn(steps(slots), kw, start, hours);
}

/** Now, then every half-hour boundary after it, up to `lastStart`. */
function starts(now: number, lastStart: number): number[] {
  const out = now <= lastStart ? [now] : [];
  for (let t = Math.floor(now / SLOT) * SLOT + SLOT; t <= lastStart; t += SLOT) out.push(t);
  return out;
}

/** The cheapest `hours`-long window starting at one of `starts`, or null. */
function cheapestOf(st: Step[], kw: number, hours: number, candidates: number[]): Window | null {
  let best: Window | null = null;
  for (const t of candidates) {
    const p = costOn(st, kw, t, hours);
    if (p != null && (best == null || p < best.pence - 1e-9)) best = windowOf(kw, hours, t, p);
  }
  return best;
}

export type Window = { start: number; end: number; pence: number; avgPrice: number };

export type AgileResult = {
  kwh: number;
  /** Starting the moment the page was computed. Null if prices are not published to the end of the job. */
  now: Window | null;
  /** The cheapest unbroken window that starts now or on a half-hour, and ends by the deadline. */
  cheapest: Window | null;
  /** Pence saved by the cheapest window against starting now (never against the worst window). */
  savedPence: number | null;
  /** The deadline actually used: the one asked for, or the end of published prices if that is sooner. */
  deadline: number;
  deadlineCapped: boolean;
  publishedUntil: number | null;
};

const windowOf = (kw: number, hours: number, start: number, pence: number): Window => ({
  start,
  end: start + hours * HOUR,
  pence,
  avgPrice: pence / (kw * hours),
});

/**
 * Start now vs the cheapest start before `deadlineHours` from now, on Agile prices.
 * Candidates are now and every half-hour boundary after it; a job never pauses (that is Phase B).
 */
export function agileCost(slots: PriceSlot[], input: CalcInput, now: number, deadlineHours: number): AgileResult {
  const st = steps(slots);
  const kw = totalKw(input);
  const kwh = kw * input.hours;
  const publishedUntil = coveredUntil(st, now);
  const asked = now + deadlineHours * HOUR;
  const deadline = publishedUntil == null ? asked : Math.min(asked, publishedUntil);
  const base = { kwh, deadline, deadlineCapped: publishedUntil != null && asked > publishedUntil, publishedUntil };
  if (kw <= 0 || input.hours <= 0) return { ...base, now: null, cheapest: null, savedPence: null };

  const nowPence = costOn(st, kw, now, input.hours);
  const runNow = nowPence == null ? null : windowOf(kw, input.hours, now, nowPence);

  const cheapest = cheapestOf(st, kw, input.hours, starts(now, deadline - input.hours * HOUR));
  const savedPence = runNow && cheapest ? runNow.pence - cheapest.pence : null;
  return { ...base, now: runNow, cheapest, savedPence };
}

const londonDate = new Intl.DateTimeFormat("en-CA", { timeZone: "Europe/London", year: "numeric", month: "2-digit", day: "2-digit" });
const londonClock = new Intl.DateTimeFormat("en-GB", { timeZone: "Europe/London", hour: "2-digit", minute: "2-digit", hourCycle: "h23" });
/** UK calendar date, "2026-12-14". */
export const ukDate = (ms: number) => londonDate.format(ms);
const ukClock = (ms: number) => londonClock.format(ms);

/**
 * True when the published prices end on today's UK date: tomorrow's prices (which usually hold
 * the cheapest overnight hours) are not out yet, so a capped search may improve later today.
 */
export function nextDayPending(publishedUntil: number, now: number): boolean {
  return ukDate(publishedUntil - 1) === ukDate(now);
}

export type HistoryDay = { date: string; avgPence: number; cheapestPence: number; cheapest: Window };

export type HistoryMonthly = {
  /** Complete UK days the estimate uses (normally 30; fewer if Octopus has gaps). */
  days: HistoryDay[];
  kwhPerDay: number;
  /** Per MONTH_DAYS days: running at each day's average price, and in each day's cheapest block. */
  avgMonthPence: number;
  cheapestMonthPence: number;
  monthDiffPence: number;
  yearDiffPence: number;
  first: string;
  last: string;
};

/**
 * Monthly estimate from actual past Agile prices: for each complete UK day, N hours a day at that
 * day's average price against the cheapest unbroken N-hour block inside the day. The mean daily
 * difference is scaled to MONTH_DAYS days and to 365 days.
 */
export function historyMonthly(slots: PriceSlot[], kw: number, hoursPerDay: number): HistoryMonthly | null {
  if (kw <= 0 || hoursPerDay <= 0 || hoursPerDay > 24) return null;
  const byDay = new Map<string, Step[]>();
  for (const s of steps(slots)) {
    const key = ukDate(s.from);
    if (!byDay.has(key)) byDay.set(key, []);
    byDay.get(key)!.push(s);
  }
  const days: HistoryDay[] = [];
  for (const [date, st] of byDay) {
    const start = st[0].from;
    const end = st[st.length - 1].to;
    // A complete day: midnight to midnight UK time, no gaps (23 or 25 hours on clock-change days).
    const contiguous = st.every((s, i) => i === 0 || s.from === st[i - 1].to);
    if (!contiguous || ukClock(start) !== "00:00" || ukClock(end) !== "00:00" || ukDate(end - 1) !== date) continue;
    if (end - start < hoursPerDay * HOUR) continue;
    let weighted = 0;
    for (const s of st) weighted += (s.to - s.from) * s.price;
    const meanPrice = weighted / (end - start);
    const cheapest = cheapestOf(st, kw, hoursPerDay, starts(start, end - hoursPerDay * HOUR));
    if (!cheapest) continue;
    days.push({ date, avgPence: kw * hoursPerDay * meanPrice, cheapestPence: cheapest.pence, cheapest });
  }
  days.sort((a, b) => a.date.localeCompare(b.date));
  days.splice(0, Math.max(0, days.length - MONTH_DAYS)); // the most recent 30 complete days
  if (days.length === 0) return null;
  const mean = (f: (d: HistoryDay) => number) => days.reduce((a, d) => a + f(d), 0) / days.length;
  const avgDay = mean((d) => d.avgPence);
  const cheapDay = mean((d) => d.cheapestPence);
  return {
    days,
    kwhPerDay: kw * hoursPerDay,
    avgMonthPence: avgDay * MONTH_DAYS,
    cheapestMonthPence: cheapDay * MONTH_DAYS,
    monthDiffPence: (avgDay - cheapDay) * MONTH_DAYS,
    yearDiffPence: (avgDay - cheapDay) * 365,
    first: days[0].date,
    last: days[days.length - 1].date,
  };
}

/**
 * Draw with every GPU capped at `limitPct` of its rated power (the host is unchanged). A what-if:
 * it assumes the job still takes the same time, which real cards and workloads may not.
 */
export const limitedKw = (i: Pick<CalcInput, "gpuWatts" | "count" | "hostWatts">, limitPct: number) =>
  (i.gpuWatts * i.count * (limitPct / 100) + i.hostWatts) / 1000;

/** Fixed p/kWh: timing changes nothing, so there is one cost and no saving. */
export function fixedCost(input: CalcInput, pPerKwh: number) {
  const kwh = jobKwh(input);
  return { kwh, pence: kwh * pPerKwh };
}

export function fixedMonthly(kw: number, hoursPerDay: number, pPerKwh: number) {
  const kwhPerDay = kw * hoursPerDay;
  return { kwhPerDay, pence: kwhPerDay * pPerKwh * MONTH_DAYS };
}

/** 1234.5 -> "£12.35"; negatives (Agile can pay you) keep their sign: "−£0.40". */
export function fmtPounds(pence: number): string {
  const v = Math.round(pence) / 100;
  const s = `£${Math.abs(v).toFixed(2)}`;
  return v < 0 ? `−${s}` : s;
}

/**
 * Pure helpers over half-hour slots, shared by the server snapshot route and the client.
 * No "use client"/"server-only" here: both sides import it.
 */
import type { CleanWindow, Slot } from "./api";

export const SLOT_MS = 30 * 60 * 1000;
export const CLEAN_BLOCK_HOURS = [1, 4, 8, 12] as const;

/** Actual where NESO has published it, forecast otherwise. */
export const slotValue = (s: Slot): number | null => s.actual ?? s.forecast ?? null;

export const isoSeconds = (ms: number) => new Date(ms).toISOString().replace(/\.\d{3}Z$/, "Z");

/** Slots that have not finished yet (the current slot is kept). */
export const futureSlots = (slots: Slot[], now: number) => slots.filter((s) => Date.parse(s.to) > now);

/**
 * Lowest-average contiguous block of `hours`, among future slots that end within `withinHours`.
 * Pure carbon ranking (no delay penalty), same as camltc.grid.cleanest_window.
 */
export function cleanestBlock(slots: Slot[], hours: number, now: number, withinHours = 24) {
  const limit = now + withinHours * 3600_000;
  const usable = futureSlots(slots, now).filter((s) => Date.parse(s.to) <= limit);
  const size = Math.max(1, Math.ceil((hours * 60) / 30));
  let best: { start: number; end: number; avg: number } | null = null;
  for (let i = 0; i + size <= usable.length; i++) {
    const vals = usable.slice(i, i + size).map(slotValue);
    if (vals.some((v) => v == null)) continue;
    const avg = (vals as number[]).reduce((a, b) => a + b, 0) / size;
    if (!best || avg < best.avg) {
      best = { start: Math.max(Date.parse(usable[i].from), now), end: Date.parse(usable[i + size - 1].to), avg };
    }
  }
  return best;
}

export function cleanestWindows(slots: Slot[], now: number): Record<string, CleanWindow | null> {
  return Object.fromEntries(
    CLEAN_BLOCK_HOURS.map((h) => {
      const w = cleanestBlock(slots, h, now);
      return [
        `${h}h`,
        w ? { hours: h, start: isoSeconds(w.start), end: isoSeconds(w.end), avg_intensity: Math.round(w.avg * 10) / 10 } : null,
      ];
    }),
  );
}

export interface RankedBlock {
  hours: number;
  start: number;
  end: number;
  avg: number;
  rank: number;
}

/**
 * Cleanest non-overlapping blocks of `hours` in the next `withinHours`, ranked (greedy: cleanest
 * first, then the cleanest that overlaps none chosen). Same as camltc.grid.best_times.
 */
export function bestTimes(slots: Slot[], hours: number, now: number, top = 3, withinHours = 48): RankedBlock[] {
  const usable = futureSlots(slots, now).filter((s) => Date.parse(s.from) < now + withinHours * 3600_000);
  const size = Math.max(1, Math.ceil((hours * 60) / 30));
  const candidates: { i: number; avg: number }[] = [];
  for (let i = 0; i + size <= usable.length; i++) {
    const vals = usable.slice(i, i + size).map(slotValue);
    if (vals.some((v) => v == null)) continue;
    candidates.push({ i, avg: (vals as number[]).reduce((a, b) => a + b, 0) / size });
  }
  candidates.sort((a, b) => a.avg - b.avg || a.i - b.i);
  const taken: [number, number][] = [];
  const out: RankedBlock[] = [];
  for (const c of candidates) {
    const j = c.i + size - 1;
    if (taken.some(([s, e]) => c.i <= e && s <= j)) continue;
    taken.push([c.i, j]);
    out.push({
      hours,
      start: Math.max(Date.parse(usable[c.i].from), now),
      end: Date.parse(usable[j].to),
      avg: Math.round(c.avg * 10) / 10,
      rank: out.length + 1,
    });
    if (out.length === top) break;
  }
  return out;
}

/** Band bounds for a slot value: value x (1 + low) .. value x (1 + high), floored at 0. */
export const bandOf = (v: number, band: { low: number; high: number }) => [Math.max(0, v * (1 + band.low)), v * (1 + band.high)];

"use client";

/**
 * The grid snapshot written every 30 min by jobs/forecast_logger.py (GitHub Actions).
 * Read client-side so "now" is the visitor's clock: past slots are dropped and the
 * snapshot's age is shown, and an old snapshot is labelled "cached", not "forecast".
 */
import { useEffect, useState } from "react";
import type { GridResponse, Slot } from "./api";

export const SNAPSHOT_URL = "/snapshot.json";
/** Older than this, the snapshot is shown as cached data rather than the current forecast. */
export const STALE_AFTER_MS = 2 * 60 * 60 * 1000;

export type Provenance = "forecast" | "actual" | "cached";

export interface GridView {
  snapshot: GridResponse;
  now: number;
  slots: Slot[];
  ageMs: number;
  stale: boolean;
  current: { value: number; kind: Provenance; from: string; to: string } | null;
}

export const slotValue = (s: Slot): number | null => s.actual ?? s.forecast ?? null;

export function viewOf(snapshot: GridResponse, now = Date.now()): GridView {
  const slots = snapshot.slots.filter((s) => Date.parse(s.to) > now);
  const ageMs = now - Date.parse(snapshot.generated_at);
  const stale = snapshot.source !== "live" || ageMs > STALE_AFTER_MS;
  const first = slots[0];
  const value = first ? slotValue(first) : null;
  const current =
    first && value != null
      ? { value, kind: (stale ? "cached" : first.actual != null ? "actual" : "forecast") as Provenance, from: first.from, to: first.to }
      : null;
  return { snapshot, now, slots, ageMs, stale, current };
}

/** Lowest-average block of `hours`, starting no earlier than now, ending within `withinHours`. */
export function cleanestWindow(view: GridView, hours: number, withinHours = 24) {
  const limit = view.now + withinHours * 3600_000;
  const slots = view.slots.filter((s) => Date.parse(s.to) <= limit);
  const size = Math.max(1, Math.ceil((hours * 60) / 30));
  let best: { start: number; end: number; avg: number } | null = null;
  for (let i = 0; i + size <= slots.length; i++) {
    const vals = slots.slice(i, i + size).map(slotValue);
    if (vals.some((v) => v == null)) continue;
    const avg = (vals as number[]).reduce((a, b) => a + b, 0) / size;
    if (!best || avg < best.avg) {
      best = { start: Math.max(Date.parse(slots[i].from), view.now), end: Date.parse(slots[i + size - 1].to), avg };
    }
  }
  return best;
}

type State = { status: "loading" } | { status: "error"; error: string } | { status: "ready"; view: GridView };

export function useGridSnapshot(): State {
  const [state, setState] = useState<State>({ status: "loading" });
  useEffect(() => {
    let cancelled = false;
    fetch(SNAPSHOT_URL, { cache: "no-store" })
      .then((r) => {
        if (!r.ok) throw new Error(`snapshot.json: HTTP ${r.status}`);
        return r.json() as Promise<GridResponse>;
      })
      .then((snap) => !cancelled && setState({ status: "ready", view: viewOf(snap) }))
      .catch((e: Error) => !cancelled && setState({ status: "error", error: e.message }));
    return () => {
      cancelled = true;
    };
  }, []);
  return state;
}

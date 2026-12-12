"use client";

/**
 * The grid snapshot, served by GET /api/snapshot from the latest forecast in Neon
 * (logged every 30 min by jobs/forecast_logger.py), or a bundled fallback labelled "cached".
 * Read client-side so "now" is the visitor's clock: past slots are dropped, the data's age
 * is shown, and data older than 2 hours is labelled "cached", not "forecast".
 */
import { useEffect, useState } from "react";
import type { GridResponse, Slot } from "./api";
import { cleanestBlock, futureSlots, slotValue } from "./grid-math";

export { slotValue } from "./grid-math";

export const SNAPSHOT_URL = "/api/snapshot";
/** Older than this, the data is shown as cached rather than the current forecast. */
export const STALE_AFTER_MS = 2 * 60 * 60 * 1000;

export type Provenance = "forecast" | "actual" | "cached";

export interface GridView {
  snapshot: GridResponse;
  now: number;
  slots: Slot[];
  /** When NESO data was fetched (not when the response was built or cached). */
  fetchedAt: number;
  ageMs: number;
  stale: boolean;
  current: { value: number; kind: Provenance; from: string; to: string } | null;
}

export function viewOf(snapshot: GridResponse, now = Date.now()): GridView {
  const slots = futureSlots(snapshot.slots, now);
  const fetchedAt = Date.parse(snapshot.fetched_at ?? snapshot.generated_at);
  const ageMs = now - fetchedAt;
  const stale = snapshot.source !== "live" || ageMs > STALE_AFTER_MS;
  const first = slots[0];
  const value = first ? slotValue(first) : null;
  const current =
    first && value != null
      ? { value, kind: (stale ? "cached" : first.actual != null ? "actual" : "forecast") as Provenance, from: first.from, to: first.to }
      : null;
  return { snapshot, now, slots, fetchedAt, ageMs, stale, current };
}

/** Lowest-average block of `hours`, starting no earlier than now, ending within `withinHours`. */
export function cleanestWindow(view: GridView, hours: number, withinHours = 24) {
  return cleanestBlock(view.slots, hours, view.now, withinHours);
}

type State = { status: "loading" } | { status: "error"; error: string } | { status: "ready"; view: GridView };

/** GridResponse plus the region id the route resolved (null for national). */
export type RegionalSnapshot = GridResponse & { region_id?: number | null };

/**
 * `query` is "" (national), "region=13" or "postcode=SW1A". Refetches when it changes.
 */
export function useGridSnapshot(query = ""): State {
  const [state, setState] = useState<State>({ status: "loading" });
  useEffect(() => {
    let cancelled = false;
    setState({ status: "loading" });
    const url = query ? `${SNAPSHOT_URL}?${query}` : SNAPSHOT_URL;
    fetch(url, { cache: "no-store" })
      .then(async (r) => {
        const body = await r.json().catch(() => null);
        if (!r.ok) throw new Error(body?.error ?? `${SNAPSHOT_URL}: HTTP ${r.status}`);
        return body as RegionalSnapshot;
      })
      .then((snap) => !cancelled && setState({ status: "ready", view: viewOf(snap) }))
      .catch((e: Error) => !cancelled && setState({ status: "error", error: e.message }));
    return () => {
      cancelled = true;
    };
  }, [query]);
  return state;
}

export type JsonState<T> = { status: "idle" | "loading" } | { status: "error"; error: string } | { status: "ready"; data: T };

/** GET a JSON route; `url` null means "nothing to fetch" (idle). */
export function useJson<T>(url: string | null): JsonState<T> {
  const [state, setState] = useState<JsonState<T>>({ status: url ? "loading" : "idle" });
  useEffect(() => {
    if (!url) {
      setState({ status: "idle" });
      return;
    }
    let cancelled = false;
    setState({ status: "loading" });
    fetch(url, { cache: "no-store" })
      .then(async (r) => {
        const body = await r.json().catch(() => null);
        if (!r.ok) throw new Error(body?.error ?? `HTTP ${r.status}`);
        return body as T;
      })
      .then((data) => !cancelled && setState({ status: "ready", data }))
      .catch((e: Error) => !cancelled && setState({ status: "error", error: e.message }));
    return () => {
      cancelled = true;
    };
  }, [url]);
  return state;
}

"use client";

import { useEffect, useState } from "react";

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

import "server-only";

import { cacheLife } from "next/cache";
import type { HardwareResponse } from "@/lib/api";
import { sqlFor } from "./db";

/** Same wording as camltc.hardware.LIBRARY_BASIS. */
const BASIS = "vendor-rated board power (spec sheet), not measured draw";

/**
 * The hardware library straight from the Neon `hardware` table (the same rows GET /hardware on
 * the API serves), GPUs first by watts. Cached for an hour; null without a database.
 */
export async function loadHardware(): Promise<HardwareResponse | null> {
  "use cache";
  const url = process.env.DATABASE_URL;
  if (!url) {
    cacheLife("seconds");
    return null;
  }
  try {
    const rows = (await sqlFor(url).query(
      `SELECT key, label, vendor, kind, power_w AS watts FROM hardware ORDER BY kind DESC, power_w, label`,
    )) as unknown as { key: string; label: string; vendor: string; kind: string; watts: number }[];
    if (rows.length === 0) throw new Error("hardware table is empty");
    cacheLife("hours");
    return { source: "database", detail: "hardware table", basis: BASIS, items: rows.map((r) => ({ ...r, kind: r.kind === "cpu" ? ("cpu" as const) : ("gpu" as const), watts: Number(r.watts) })) };
  } catch (e) {
    cacheLife("seconds");
    console.warn(`hardware: unavailable (${e instanceof Error ? e.message : "error"})`);
    return null;
  }
}

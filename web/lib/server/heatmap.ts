import "server-only";

import { cacheLife } from "next/cache";
import type { HeatmapResponse } from "@/lib/api";
import { regionName } from "@/lib/regions";
import { sqlFor, UTC } from "./db";

const WEEKS = 8;
const DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

/**
 * Median intensity by weekday x hour (UK time) over the last 8 weeks of NESO history
 * (provider "neso-history"), the same computation as camltc.grid.clean_hours_heatmap.
 * National uses actuals; regions use forecasts (NESO publishes no regional actuals).
 * Cached for an hour; null without a database or history.
 */
export async function loadHeatmap(region: number | null): Promise<HeatmapResponse | null> {
  "use cache";
  const url = process.env.DATABASE_URL;
  if (!url) {
    cacheLife("seconds");
    return null;
  }
  try {
    const sql = sqlFor(url);
    const key = region == null ? "national" : `region:${region}`;
    const where = `provider = 'neso-history' AND region = $1 AND slot_from >= now() - make_interval(weeks => $2)
                   AND coalesce(actual, forecast) IS NOT NULL`;
    const [cells, meta] = await Promise.all([
      sql.query(
        `SELECT extract(isodow FROM slot_from AT TIME ZONE 'Europe/London')::int - 1 AS dow,
                extract(hour FROM slot_from AT TIME ZONE 'Europe/London')::int AS hour,
                percentile_cont(0.5) WITHIN GROUP (ORDER BY coalesce(actual, forecast)) AS median,
                count(*)::int AS n
         FROM forecast_log WHERE ${where} GROUP BY 1, 2`,
        [key, WEEKS],
      ) as unknown as Promise<{ dow: number; hour: number; median: number; n: number }[]>,
      sql.query(
        `SELECT count(*)::int AS slots, avg((actual IS NOT NULL)::int)::float AS actual_share,
                ${UTC("min(slot_from)")} AS first, ${UTC("max(slot_to)")} AS last
         FROM forecast_log WHERE ${where}`,
        [key, WEEKS],
      ) as unknown as Promise<{ slots: number; actual_share: number | null; first: string | null; last: string | null }[]>,
    ]);
    const m = meta[0];
    if (!m || m.slots === 0) {
      cacheLife("minutes");
      return null;
    }
    const grid: (number | null)[][] = DAYS.map(() => Array(24).fill(null));
    const counts: number[][] = DAYS.map(() => Array(24).fill(0));
    for (const c of cells) {
      grid[c.dow][c.hour] = Math.round(Number(c.median) * 10) / 10;
      counts[c.dow][c.hour] = c.n;
    }
    cacheLife("hours");
    return {
      region: regionName(region),
      weeks: WEEKS,
      tz: "Europe/London",
      days: DAYS,
      cells: grid,
      counts,
      basis: (m.actual_share ?? 0) >= 0.5 ? "actual" : "forecast",
      slots: m.slots,
      from: m.first,
      to: m.last,
    };
  } catch (e) {
    cacheLife("seconds");
    console.warn(`heatmap: unavailable (${e instanceof Error ? e.name : "error"})`);
    return null;
  }
}

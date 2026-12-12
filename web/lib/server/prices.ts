import "server-only";

import { cacheLife } from "next/cache";
import type { PricesResponse } from "@/lib/api";
import { REGIONS } from "@/lib/regions";

/**
 * Octopus Agile half-hourly unit rates for a NESO region, as camltc/providers/octopus.py:
 * the current Agile import product, the region's tariff letter, prices from now to the end
 * of publication (about 23:00 the next day). Cached 30 minutes; null if Octopus is unavailable.
 */
const BASE = "https://api.octopus.energy/v1";
const LETTERS: Record<number, string> = {
  1: "P", 2: "N", 3: "G", 4: "F", 5: "M", 6: "D", 7: "K", 8: "E", 9: "B", 10: "A", 11: "L", 12: "H", 13: "C", 14: "J",
};

async function getJson(url: string): Promise<unknown> {
  const res = await fetch(url, { headers: { Accept: "application/json" }, cache: "no-store", signal: AbortSignal.timeout(10_000) });
  if (!res.ok) throw new Error(`HTTP ${res.status}`);
  return res.json();
}

type Product = { code: string; direction?: string; available_from?: string; available_to?: string | null };
type Rate = { valid_from: string; valid_to: string; value_inc_vat: number | null };

const iso = (s: string) => new Date(s).toISOString().replace(/\.\d{3}Z$/, "Z");

export async function loadPrices(region: number): Promise<PricesResponse | null> {
  "use cache";
  try {
    const products = (await getJson(`${BASE}/products/?brand=OCTOPUS_ENERGY&is_business=false`)) as { results?: Product[] };
    const agile = (products.results ?? [])
      .filter((p) => p.code.startsWith("AGILE-") && p.direction === "IMPORT" && !p.available_to)
      .sort((a, b) => (b.available_from ?? "").localeCompare(a.available_from ?? ""))[0];
    if (!agile) throw new Error("no current Agile product");
    const tariff = `E-1R-${agile.code}-${LETTERS[region]}`;
    const from = new Date(Math.floor(Date.now() / 1_800_000) * 1_800_000).toISOString().slice(0, 16) + "Z";
    const rates = (await getJson(
      `${BASE}/products/${agile.code}/electricity-tariffs/${tariff}/standard-unit-rates/?period_from=${from}&page_size=1500`,
    )) as { results?: Rate[] };
    const slots = (rates.results ?? [])
      .filter((r) => r.value_inc_vat != null)
      .map((r) => ({ from: iso(r.valid_from), to: iso(r.valid_to), price: Number(r.value_inc_vat) }))
      .sort((a, b) => a.from.localeCompare(b.from));
    if (slots.length === 0) throw new Error("no prices published");
    cacheLife({ stale: 300, revalidate: 1800, expire: 7200 });
    const name = REGIONS[region];
    return {
      region: name,
      source: "live",
      detail: `live · fetched ${new Date().toISOString().slice(11, 16)} UTC`,
      tariff,
      unit: "p/kWh",
      label: `Octopus Agile unit rate (${name}, tariff ${tariff}), p/kWh as published, excludes the standing charge. A household tariff used as a price signal.`,
      published_until: slots[slots.length - 1].to,
      slots,
    };
  } catch (e) {
    cacheLife("seconds");
    console.warn(`prices: unavailable (${e instanceof Error ? e.message : "error"})`);
    return null;
  }
}

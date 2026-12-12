import "server-only";

import { cacheLife } from "next/cache";
import { REGIONS } from "@/lib/regions";

/** NESO region for an outward postcode (cached a day), or null when NESO has no match. */
export async function regionForPostcode(outward: string): Promise<{ id: number; name: string } | null> {
  "use cache";
  cacheLife("days");
  const res = await fetch(`https://api.carbonintensity.org.uk/regional/postcode/${encodeURIComponent(outward)}`, {
    headers: { Accept: "application/json" },
    cache: "no-store",
    signal: AbortSignal.timeout(10_000),
  });
  if (res.status === 400) return null; // "No postcode match can be found."
  if (!res.ok) throw new Error(`NESO postcode lookup: HTTP ${res.status}`);
  const body = (await res.json()) as { data?: { regionid?: number }[] };
  const id = body.data?.[0]?.regionid;
  return id && REGIONS[id] ? { id, name: REGIONS[id] } : null;
}

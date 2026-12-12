/** NESO's 14 DNO regions (same ids as camltc.providers.neso.REGIONS). Shared by client and server. */
export const REGIONS: Record<number, string> = {
  1: "North Scotland",
  2: "South Scotland",
  3: "North West England",
  4: "North East England",
  5: "Yorkshire",
  6: "North Wales & Merseyside",
  7: "South Wales",
  8: "West Midlands",
  9: "East Midlands",
  10: "East England",
  11: "South West England",
  12: "South England",
  13: "London",
  14: "South East England",
};

export const NATIONAL_NAME = "GB (national)";

export const regionName = (id: number | null) => (id == null ? NATIONAL_NAME : (REGIONS[id] ?? NATIONAL_NAME));

/** "13" -> 13; anything else (missing, "national", out of range) -> null. */
export function parseRegion(v: string | null | undefined): number | null {
  const n = Number(v);
  return Number.isInteger(n) && n >= 1 && n <= 14 ? n : null;
}

/** Outward postcode ("SW1A 1AA" -> "SW1A"), or null if it does not look like one. */
export function parsePostcode(v: string | null | undefined): string | null {
  const out = (v ?? "").trim().toUpperCase().split(/\s+/)[0];
  return /^[A-Z]{1,2}[0-9][A-Z0-9]?$/.test(out) ? out : null;
}

/**
 * The calculator's inputs live in the URL so a result can be shared. Every field is parsed
 * defensively: a bad or missing value falls back to the default, never to an error page.
 * The defaults are starting inputs for the form, not data.
 */
import { parseRegion } from "@/lib/regions";

export type Tariff = "agile" | "fixed";

export type CalcForm = {
  gpu: string;
  count: number;
  /** Override for the GPU's rated watts (e.g. a power-limited card); null uses the library. */
  watts: number | null;
  hostWatts: number;
  hours: number;
  /** Finish within this many hours from now. */
  within: number;
  region: number;
  tariff: Tariff;
  /** Fixed unit rate, p/kWh (fixed tariff only). */
  fixedP: number | null;
  hoursPerDay: number;
  /** Optional what-if: every GPU power-limited to this % of its rated power. */
  limitPct: number | null;
};

/** Same host overhead as the planner (camltc.planner.DEFAULT_HOST_WATTS). */
export const DEFAULT_HOST_WATTS = 150;
/** Agile publishes up to about 23:00 the next day, so deadlines beyond 48h cannot be priced. */
export const MAX_WITHIN = 48;

export const DEFAULT_FORM: CalcForm = {
  gpu: "rtx4090",
  count: 1,
  watts: null,
  hostWatts: DEFAULT_HOST_WATTS,
  hours: 4,
  within: 24,
  region: 13,
  tariff: "agile",
  fixedP: null,
  hoursPerDay: 4,
  limitPct: null,
};

function num(v: string | null, min: number, max: number, fallback: number, step = 0): number {
  if (v == null || v.trim() === "") return fallback;
  const n = Number(v);
  if (!Number.isFinite(n) || n < min || n > max) return fallback;
  return step ? Math.round(n / step) * step : n;
}

export function formFromQuery(q: URLSearchParams): CalcForm {
  const d = DEFAULT_FORM;
  const gpu = q.get("gpu");
  const tariff: Tariff = q.get("tariff") === "fixed" ? "fixed" : "agile";
  const fixedRaw = q.get("p");
  return {
    gpu: gpu && /^[a-z0-9-]{1,64}$/.test(gpu) ? gpu : d.gpu,
    count: num(q.get("n"), 1, 64, d.count, 1),
    watts: q.get("w") ? num(q.get("w"), 1, 5000, NaN) || null : null,
    hostWatts: num(q.get("host"), 0, 5000, d.hostWatts),
    hours: num(q.get("h"), 0.5, MAX_WITHIN, d.hours, 0.5),
    within: num(q.get("within"), 0.5, MAX_WITHIN, d.within, 0.5),
    region: parseRegion(q.get("region")) ?? d.region,
    tariff,
    fixedP: fixedRaw ? num(fixedRaw, 0, 500, NaN) || null : null,
    hoursPerDay: num(q.get("daily"), 0.5, 24, d.hoursPerDay, 0.5),
    limitPct: q.get("limit") ? num(q.get("limit"), 10, 99, NaN, 1) || null : null,
  };
}

export function queryFromForm(f: CalcForm): string {
  const q = new URLSearchParams();
  q.set("gpu", f.gpu);
  q.set("n", String(f.count));
  if (f.watts != null) q.set("w", String(f.watts));
  q.set("host", String(f.hostWatts));
  q.set("h", String(f.hours));
  q.set("within", String(f.within));
  q.set("region", String(f.region));
  q.set("tariff", f.tariff);
  if (f.tariff === "fixed" && f.fixedP != null) q.set("p", String(f.fixedP));
  q.set("daily", String(f.hoursPerDay));
  if (f.limitPct != null) q.set("limit", String(f.limitPct));
  return q.toString();
}

/** A message for the first problem in the form, or null if it can be calculated. */
export function formError(f: CalcForm): string | null {
  if (!(f.count >= 1 && f.count <= 64)) return "GPU count: between 1 and 64.";
  if (f.watts != null && !(f.watts > 0 && f.watts <= 5000)) return "Watts per GPU: between 1 and 5000, or empty for the library value.";
  if (!(f.hostWatts >= 0 && f.hostWatts <= 5000)) return "Host watts: between 0 and 5000.";
  if (!(f.hours >= 0.5 && f.hours <= MAX_WITHIN)) return `Job length: between 0.5 and ${MAX_WITHIN} hours.`;
  if (!(f.within >= f.hours)) return "Deadline: give the job at least its own length to finish.";
  if (f.within > MAX_WITHIN) return `Deadline: at most ${MAX_WITHIN} hours ahead (Agile is published about a day ahead).`;
  if (!(f.hoursPerDay >= 0.5 && f.hoursPerDay <= 24)) return "Hours a day: between 0.5 and 24.";
  if (f.limitPct != null && !(f.limitPct >= 10 && f.limitPct <= 99)) return "Power limit: between 10% and 99%, or empty for none.";
  if (f.tariff === "fixed" && !(f.fixedP != null && f.fixedP > 0 && f.fixedP <= 500)) return "Fixed tariff: enter your unit rate in p/kWh.";
  return null;
}

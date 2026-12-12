/**
 * Plan form state <-> URL query params <-> POST /plan body <-> Python snippet.
 * The URL is the source of truth, so a plan can be shared by copying the address.
 */
import type { PlanRequest } from "./api";
import { parsePostcode, parseRegion } from "./regions";

export type Objective = "carbon" | "balanced" | "cost";

export interface PlanForm {
  name: string;
  gpu: string;
  count: number;
  /** Per-GPU watts override; null uses the hardware library. */
  watts: number | null;
  /** Host overhead per machine (CPU, RAM, cooling), W; 0 leaves it out. */
  hostWatts: number;
  gpusPerMachine: number;
  hours: number;
  /** ISO UTC, e.g. 2026-12-13T09:00:00.000Z; null = finish within the forecast. */
  deadline: string | null;
  region: number | null;
  postcode: string | null;
  pause: boolean;
  overhead: number;
  minChunk: number;
  objective: Objective;
}

/** Starting values for an empty form (inputs the user changes, not data). Match the API defaults. */
export const FORM_DEFAULTS: PlanForm = {
  name: "",
  gpu: "a100",
  count: 1,
  watts: null,
  hostWatts: 150,
  gpusPerMachine: 8,
  hours: 4,
  deadline: null,
  region: null,
  postcode: null,
  pause: true,
  overhead: 8,
  minChunk: 60,
  objective: "carbon",
};

const num = (v: string | null, min: number, max: number): number | null => {
  if (v == null || v.trim() === "") return null;
  const n = Number(v);
  return Number.isFinite(n) && n >= min && n <= max ? n : null;
};

export function formFromQuery(q: URLSearchParams): PlanForm {
  const d = FORM_DEFAULTS;
  const deadline = q.get("deadline");
  const objective = q.get("objective");
  const postcode = parsePostcode(q.get("postcode"));
  return {
    name: (q.get("name") ?? d.name).slice(0, 80),
    gpu: /^[a-z0-9-]{1,40}$/.test(q.get("gpu") ?? "") ? q.get("gpu")! : d.gpu,
    count: Math.round(num(q.get("count"), 1, 4096) ?? d.count),
    watts: num(q.get("watts"), 1, 5000),
    hostWatts: num(q.get("host_watts"), 0, 5000) ?? d.hostWatts,
    gpusPerMachine: Math.round(num(q.get("gpm"), 1, 16) ?? d.gpusPerMachine),
    hours: num(q.get("hours"), 0.5, 48) ?? d.hours,
    deadline: deadline && !Number.isNaN(Date.parse(deadline)) ? new Date(deadline).toISOString() : null,
    region: postcode ? null : parseRegion(q.get("region")),
    postcode,
    pause: q.has("pause") ? q.get("pause") === "1" : d.pause,
    overhead: num(q.get("overhead"), 0, 240) ?? d.overhead,
    minChunk: num(q.get("min_chunk"), 30, 720) ?? d.minChunk,
    objective: objective === "balanced" || objective === "cost" ? objective : "carbon",
  };
}

/** Only values that differ from the defaults go in the URL, so links stay short. */
export function queryFromForm(f: PlanForm): URLSearchParams {
  const q = new URLSearchParams();
  const d = FORM_DEFAULTS;
  if (f.name) q.set("name", f.name);
  if (f.gpu !== d.gpu) q.set("gpu", f.gpu);
  if (f.count !== d.count) q.set("count", String(f.count));
  if (f.watts != null) q.set("watts", String(f.watts));
  if (f.hostWatts !== d.hostWatts) q.set("host_watts", String(f.hostWatts));
  if (f.gpusPerMachine !== d.gpusPerMachine) q.set("gpm", String(f.gpusPerMachine));
  q.set("hours", String(f.hours));
  if (f.deadline) q.set("deadline", f.deadline.replace(":00.000Z", "Z"));
  if (f.postcode) q.set("postcode", f.postcode);
  else if (f.region) q.set("region", String(f.region));
  if (f.pause !== d.pause) q.set("pause", f.pause ? "1" : "0");
  if (f.overhead !== d.overhead) q.set("overhead", String(f.overhead));
  if (f.minChunk !== d.minChunk) q.set("min_chunk", String(f.minChunk));
  if (f.objective !== d.objective) q.set("objective", f.objective);
  return q;
}

export function requestFromForm(f: PlanForm): PlanRequest {
  return {
    name: f.name || null,
    gpu: f.gpu,
    gpu_count: f.count,
    watts_per_gpu: f.watts,
    host_watts: f.hostWatts,
    gpus_per_machine: f.gpusPerMachine,
    compute_hours: f.hours,
    deadline: f.deadline,
    interruptible: f.pause,
    resume_overhead_min: f.overhead,
    min_chunk_min: f.minChunk,
    region: f.postcode ? null : f.region,
    postcode: f.postcode,
    objective: f.objective,
  };
}

/** plan_job is newer than the latest PyPI release (0.1.8), so snippets install from GitHub for now. */
export const INSTALL_PLAN_JOB = 'pip install "caml-tc @ git+https://github.com/sufirehman/carbon-aware-ml-scheduler"';

const py = (v: string | number | boolean) => (typeof v === "boolean" ? (v ? "True" : "False") : typeof v === "string" ? JSON.stringify(v) : String(v));

/** The same plan from Python (camltc.plan_job), for "Copy code". */
export function snippetFromForm(f: PlanForm): string {
  const d = FORM_DEFAULTS;
  const args: [string, string | number | boolean][] = [
    ["compute_hours", f.hours],
    ["gpu", f.gpu],
    ["gpu_count", f.count],
  ];
  if (f.watts != null) args.push(["watts_per_gpu", f.watts]);
  if (f.hostWatts !== d.hostWatts) args.push(["host_watts", f.hostWatts]);
  if (f.gpusPerMachine !== d.gpusPerMachine) args.push(["gpus_per_machine", f.gpusPerMachine]);
  if (f.deadline) args.push(["deadline", f.deadline.replace(":00.000Z", "Z")]);
  args.push(["interruptible", f.pause]);
  if (f.pause && f.overhead !== d.overhead) args.push(["resume_overhead_min", f.overhead]);
  if (f.pause && f.minChunk !== d.minChunk) args.push(["min_chunk_min", f.minChunk]);
  if (f.postcode) args.push(["postcode", f.postcode]);
  else if (f.region) args.push(["region_id", f.region]);
  if (f.objective !== d.objective) args.push(["objective", f.objective]);
  return [
    "import camltc",
    "",
    "plan = camltc.plan_job(",
    ...args.map(([k, v]) => `    ${k}=${py(v)},`),
    ")",
    'best = plan["options"][plan["recommended"]]',
    'print(best["label"], best["segments"], best["savings_vs_run_now"])',
  ].join("\n");
}

/** Machines needed for the host overhead: a partly-filled machine still counts. Same as camltc. */
export const machinesFor = (f: Pick<PlanForm, "count" | "gpusPerMachine">) => Math.ceil(f.count / Math.max(1, f.gpusPerMachine));

/** A FastAPI error body as one readable line. */
export function errorText(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail))
    return detail.map((e: { loc?: unknown[]; msg?: string }) => `${(e.loc ?? []).slice(1).join(".")}: ${e.msg ?? ""}`).join("; ");
  return "The planner returned an error";
}

/** datetime-local value (browser local time) <-> ISO UTC. */
export const toLocalInput = (iso: string | null) => {
  if (!iso) return "";
  const d = new Date(iso);
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}`;
};
export const fromLocalInput = (v: string) => (v && !Number.isNaN(Date.parse(v)) ? new Date(v).toISOString() : null);

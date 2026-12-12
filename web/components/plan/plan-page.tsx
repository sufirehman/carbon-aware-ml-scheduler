"use client";

import { useEffect, useMemo, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Check, Copy, Link2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { DataLabel } from "@/components/data-label";
import { ChartLegend, IntensityChart, type Highlight } from "@/components/charts/intensity-chart";
import { api, ApiError, type HardwareResponse, type PlanOption, type PlanResponse, type PlanSlot, type Slot } from "@/lib/api";
import {
  errorText,
  formFromQuery,
  INSTALL_PLAN_JOB,
  machinesFor,
  fromLocalInput,
  queryFromForm,
  requestFromForm,
  snippetFromForm,
  toLocalInput,
  type Objective,
  type PlanForm,
} from "@/lib/plan-form";
import { REGIONS, parsePostcode } from "@/lib/regions";
import { fmtDateTime, fmtDayTime, fmtDuration, fmtTime } from "@/lib/format";
import { cn } from "@/lib/utils";

type OptionKey = "run_now" | "best_window" | "split";
type PlanState =
  | { status: "loading"; slow: boolean }
  | { status: "error"; error: string; notConnected: boolean }
  | { status: "ready"; plan: PlanResponse };

const OBJECTIVES: { key: Objective; label: string }[] = [
  { key: "carbon", label: "Carbon" },
  { key: "balanced", label: "Balanced" },
  { key: "cost", label: "Cost" },
];

const kg = (v: number) => (v < 10 ? v.toFixed(2) : v.toFixed(1));
const gbp = (v: number) => `£${v.toFixed(2)}`;

/* ---------------------------------------------------------------------------------------- */

export function PlanPageBody() {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const query = params.toString();
  const form = useMemo(() => formFromQuery(new URLSearchParams(query)), [query]);
  const [nonce, setNonce] = useState(0);
  const [state, setState] = useState<PlanState>({ status: "loading", slow: false });
  const [hardware, setHardware] = useState<HardwareResponse | null>(null);

  useEffect(() => {
    api.hardware().then(setHardware, () => setHardware(null));
  }, []);

  useEffect(() => {
    let cancelled = false;
    setState({ status: "loading", slow: false });
    // A free Render instance sleeps when idle; say so if the first answer is slow.
    const slowTimer = setTimeout(() => !cancelled && setState((s) => (s.status === "loading" ? { status: "loading", slow: true } : s)), 5000);
    api
      .plan(requestFromForm(form))
      .then((plan) => !cancelled && setState({ status: "ready", plan }))
      .catch((e: unknown) => {
        if (cancelled) return;
        const notConnected = e instanceof ApiError && e.status === 0;
        const error = e instanceof ApiError ? errorText(e.detail) : "Could not reach the planner API";
        setState({ status: "error", error, notConnected });
      })
      .finally(() => clearTimeout(slowTimer));
    return () => {
      cancelled = true;
      clearTimeout(slowTimer);
    };
  }, [form, nonce]);

  const submit = (next: PlanForm) => {
    const q = queryFromForm(next).toString();
    if (q === query) setNonce((n) => n + 1);
    else router.replace(`${pathname}?${q}`, { scroll: false });
  };

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-[380px_minmax(0,1fr)]">
      <PlanFormCard key={query} initial={form} hardware={hardware} onSubmit={submit} busy={state.status === "loading"} />
      <div className="min-w-0 space-y-6">
        {state.status === "ready" ? (
          <PlanResults key={query + nonce} plan={state.plan} form={form} />
        ) : state.status === "error" ? (
          <PlannerUnavailable error={state.error} notConnected={state.notConnected} form={form} />
        ) : (
          <Card className="gap-0 rounded-2xl p-5 ring-line sm:p-7">
            <div className="h-6 w-64 animate-pulse rounded bg-page" />
            <div className="mt-6 h-[320px] animate-pulse rounded-xl bg-page" aria-label="Planning" />
            <p className="mt-4 text-[15px] text-ink-2" role="status">
              {state.slow
                ? "Waking the planner: the API sleeps when idle and the first plan can take up to a minute."
                : "Planning against the latest NESO forecast…"}
            </p>
          </Card>
        )}
      </div>
    </div>
  );
}

/* ---------------------------------------------------------------------------------------- */

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: React.ReactNode }) {
  return (
    <label className="grid min-w-0 gap-1.5">
      <span className="text-[15px] font-medium text-ink">{label}</span>
      {children}
      {hint && <span className="text-sm text-ink-2">{hint}</span>}
    </label>
  );
}

const inputCls = "h-12 w-full min-w-0 rounded-lg border border-line bg-surface px-3.5 text-base text-ink";

function PlanFormCard({
  initial,
  hardware,
  onSubmit,
  busy,
}: {
  initial: PlanForm;
  hardware: HardwareResponse | null;
  onSubmit: (f: PlanForm) => void;
  busy: boolean;
}) {
  const [f, setF] = useState<PlanForm>(initial);
  const [postcodeText, setPostcodeText] = useState(initial.postcode ?? "");
  const [error, setError] = useState<string | null>(null);
  const set = <K extends keyof PlanForm>(k: K, v: PlanForm[K]) => setF((p) => ({ ...p, [k]: v }));
  const items = hardware?.items ?? [];
  const selected = items.find((i) => i.key === f.gpu);

  return (
    <Card className="h-fit min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
      <form
        className="grid gap-5"
        onSubmit={(e) => {
          e.preventDefault();
          let postcode: string | null = null;
          if (postcodeText.trim()) {
            postcode = parsePostcode(postcodeText);
            if (!postcode) return setError("Postcode: enter the first part of a UK postcode, e.g. SW1A or RG10.");
          }
          if (!(f.hours > 0 && f.hours <= 48)) return setError("Compute hours: between 0.5 and 48 (the forecast is 48h).");
          if (f.deadline && Date.parse(f.deadline) <= Date.now()) return setError("Deadline: pick a time in the future.");
          setError(null);
          onSubmit({ ...f, postcode, region: postcode ? null : f.region });
        }}
      >
        <Field label="Job name">
          <input className={inputCls} value={f.name} onChange={(e) => set("name", e.target.value)} placeholder="optional, e.g. llama-ft-08" maxLength={80} />
        </Field>

        <div className="grid grid-cols-[minmax(0,1fr)_96px] gap-3">
          <Field label="GPU">
            <select className={inputCls} value={f.gpu} onChange={(e) => set("gpu", e.target.value)}>
              {items.length === 0 && <option value={f.gpu}>{f.gpu}</option>}
              {items.map((i) => (
                <option key={i.key} value={i.key}>
                  {i.label} · {i.watts} W
                </option>
              ))}
            </select>
          </Field>
          <Field label="Count">
            <input className={inputCls + " num"} type="number" min={1} max={4096} step={1} value={f.count} onChange={(e) => set("count", Math.max(1, Math.round(+e.target.value || 1)))} />
          </Field>
        </div>

        <Field
          label="Watts per GPU"
          hint={
            selected
              ? `Empty uses the library: ${selected.watts} W rated board power (${hardware?.source === "database" ? "hardware table" : "bundled list"}).`
              : "Empty uses the hardware library's rated board power."
          }
        >
          <input
            className={inputCls + " num"}
            type="number"
            min={1}
            max={5000}
            value={f.watts ?? ""}
            placeholder={selected ? String(selected.watts) : "library"}
            onChange={(e) => set("watts", e.target.value === "" ? null : +e.target.value)}
          />
        </Field>

        <div className="grid grid-cols-[minmax(0,1fr)_120px] gap-3">
          <Field label="Host overhead (W per machine)">
            <input
              className={inputCls + " num"}
              type="number"
              min={0}
              max={5000}
              step={10}
              value={f.hostWatts}
              onChange={(e) => set("hostWatts", Math.max(0, +e.target.value || 0))}
            />
          </Field>
          <Field label="GPUs per machine">
            <input
              className={inputCls + " num"}
              type="number"
              min={1}
              max={16}
              step={1}
              value={f.gpusPerMachine}
              onChange={(e) => set("gpusPerMachine", Math.min(16, Math.max(1, Math.round(+e.target.value || 1))))}
            />
          </Field>
        </div>
        <p className="-mt-2 text-sm text-ink-2">
          CPU, RAM and cooling on top of the GPUs:{" "}
          {f.hostWatts > 0
            ? `${machinesFor(f)} machine${machinesFor(f) > 1 ? "s" : ""} × ${f.hostWatts} W = ${machinesFor(f) * f.hostWatts} W.`
            : "left out."}{" "}
          Estimated; 0 leaves it out.
        </p>

        <Field label="Compute hours">
          <input className={inputCls + " num"} type="number" min={0.5} max={48} step={0.5} value={f.hours} onChange={(e) => set("hours", +e.target.value)} />
        </Field>
        <div className="grid gap-3">
          <Field label="Deadline (your local time)">
            <input
              className={inputCls + " num"}
              type="datetime-local"
              value={toLocalInput(f.deadline)}
              onChange={(e) => set("deadline", fromLocalInput(e.target.value))}
            />
          </Field>
        </div>
        {!f.deadline && <p className="-mt-2 text-sm text-ink-2">No deadline: the plan finishes within the current forecast.</p>}

        <div className="grid grid-cols-[minmax(0,1fr)_112px] gap-3">
          <Field label="Region">
            <select
              className={inputCls}
              value={postcodeText.trim() ? "postcode" : (f.region ?? "national")}
              onChange={(e) => {
                setPostcodeText("");
                set("region", e.target.value === "national" ? null : Number(e.target.value));
              }}
            >
              <option value="national">GB (national)</option>
              {Object.entries(REGIONS).map(([id, name]) => (
                <option key={id} value={id}>
                  {name}
                </option>
              ))}
              {postcodeText.trim() && <option value="postcode">By postcode</option>}
            </select>
          </Field>
          <Field label="or postcode">
            <input className={inputCls + " font-mono uppercase"} value={postcodeText} onChange={(e) => setPostcodeText(e.target.value)} placeholder="SW1A" />
          </Field>
        </div>

        <div className="rounded-xl border border-line p-4">
          <label className="flex items-start justify-between gap-4">
            <span>
              <span className="block text-base font-semibold text-ink">Can pause</span>
              <span className="block text-[15px] text-ink-2">Resumes from checkpoints, so the run can be split</span>
            </span>
            <input type="checkbox" className="mt-1 size-6 accent-brand" checked={f.pause} onChange={(e) => set("pause", e.target.checked)} />
          </label>
          {f.pause && (
            <div className="mt-4 grid grid-cols-2 gap-3">
              <Field label="Resume overhead (min)">
                <input className={inputCls + " num"} type="number" min={0} max={240} value={f.overhead} onChange={(e) => set("overhead", +e.target.value)} />
              </Field>
              <Field label="Shortest run (min)">
                <input className={inputCls + " num"} type="number" min={30} max={720} step={30} value={f.minChunk} onChange={(e) => set("minChunk", +e.target.value)} />
              </Field>
            </div>
          )}
        </div>

        <fieldset className="grid gap-1.5">
          <legend className="mb-1.5 text-[15px] font-medium text-ink">Optimise for</legend>
          <div className="grid grid-cols-3 overflow-hidden rounded-lg border border-line">
            {OBJECTIVES.map((o) => (
              <button
                key={o.key}
                type="button"
                aria-pressed={f.objective === o.key}
                onClick={() => set("objective", o.key)}
                className={cn("h-12 text-base", f.objective === o.key ? "bg-brand font-semibold text-white" : "text-ink hover:bg-page", o.key !== "carbon" && "border-l border-line")}
              >
                {o.label}
              </button>
            ))}
          </div>
          <span className="text-sm text-ink-2">Balanced weighs carbon and price equally, each against running now.</span>
        </fieldset>

        {error && (
          <p className="rounded-lg border border-warn-line bg-warn-bg p-3 text-[15px] text-warn" role="alert">
            {error}
          </p>
        )}
        <Button type="submit" variant="outline" className="h-12 text-base font-semibold" disabled={busy}>
          {busy ? "Planning…" : "Update plan"}
        </Button>
      </form>
    </Card>
  );
}

/* ---------------------------------------------------------------------------------------- */

function toSlots(slots: PlanSlot[]): Slot[] {
  return slots.map((s) => ({
    from: s.from,
    to: s.to,
    forecast: s.kind === "forecast" ? s.intensity : null,
    actual: s.kind === "actual" ? s.intensity : null,
    index: null,
  }));
}

function headline(o: PlanOption, deadline: string | null) {
  const finish = fmtDayTime(o.finish);
  const lead = deadline ? ` · ${fmtDuration(Date.parse(deadline) - Date.parse(o.finish))} before deadline` : "";
  if (o.option === "run_now") return `Start now, finished ${finish}${lead}`;
  if (o.option === "best_window") return `One run from ${fmtDayTime(o.start)}, finished ${finish}${lead}`;
  return `${o.segments.length} runs, finished ${finish}${lead}`;
}

function PlanResults({ plan, form }: { plan: PlanResponse; form: PlanForm }) {
  const rec = plan.recommended as OptionKey;
  const [shown, setShown] = useState<OptionKey>(rec);
  const opts = plan.options;
  const o = (opts[shown] ?? opts[rec])!;
  const slots = useMemo(() => toSlots(plan.slots), [plan.slots]);
  const now = Date.parse(plan.now);
  const highlights = useMemo<Highlight[]>(
    () =>
      o.segments.map((s, i) => ({
        start: Date.parse(s.start),
        end: Date.parse(s.end),
        label: o.segments.length > 1 ? `Run ${i + 1}` : "Run",
      })),
    [o],
  );
  const pct = o.savings_vs_run_now.emissions_pct;
  const deadline = plan.deadline ? Date.parse(plan.deadline) : null;

  return (
    <>
      <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div className="min-w-0">
            <div className="font-mono text-sm font-semibold tracking-wider text-brand uppercase">
              {shown === rec ? "Recommended" : "Showing"} · {o.label}
            </div>
            <h2 className="mt-1.5 text-2xl font-semibold text-ink md:text-[28px]">{headline(o, plan.deadline)}</h2>
          </div>
          <div className="text-right">
            <div className={cn("num text-4xl font-semibold", pct > 0.5 ? "text-brand" : "text-ink")}>
              {o.option === "run_now" ? "Baseline" : pct > 0.5 ? `−${Math.round(pct)}%` : pct < -0.5 ? `+${Math.round(-pct)}%` : "±0%"}
            </div>
            <div className="text-[15px] text-ink-2">CO₂ vs running now</div>
          </div>
        </div>

        <div className="mt-5">
          <IntensityChart
            slots={slots}
            now={now}
            highlights={highlights}
            deadline={deadline}
            height={320}
            ariaLabel={`Average carbon intensity forecast with the ${o.label.toLowerCase()} run segments shaded${deadline ? " and the deadline marked" : ""}`}
          />
        </div>
        <div className="mt-3">
          <ChartLegend plan deadline={deadline != null && deadline <= Date.parse(plan.forecast.horizon_end)} />
        </div>

        <div className="mt-5 flex flex-wrap gap-2.5">
          {o.segments.map((s) => (
            <span key={s.start} className="num rounded-lg border border-brand-line bg-brand-tint px-3.5 py-2 text-[15px] text-brand">
              {fmtDayTime(s.start)}–{fmtTime(s.end)} · {fmtDuration(s.minutes * 60_000)}
            </span>
          ))}
          {o.pauses > 0 && (
            <span className="num rounded-lg border border-line bg-page px-3.5 py-2 text-[15px] text-ink-2">
              {o.pauses} pause{o.pauses > 1 ? "s" : ""} · {plan.resume_overhead_min} min resume overhead each
            </span>
          )}
        </div>

        <p className="mt-5 flex flex-wrap items-center gap-2 text-sm text-ink-2">
          <DataLabel kind={plan.forecast.source === "cached" ? "cached" : "forecast"}>planned {fmtDateTime(plan.now)}</DataLabel>
          {plan.forecast.signal} · {plan.forecast.region ?? "GB"} · forecast to {fmtDayTime(plan.forecast.horizon_end)}
        </p>
        {plan.notes.length > 0 && (
          <ul className="mt-3 space-y-1.5 text-[15px] text-ink-2">
            {plan.notes.map((n) => (
              <li key={n}>· {n}</li>
            ))}
          </ul>
        )}
      </Card>

      <div className="grid grid-cols-1 gap-6 2xl:grid-cols-[minmax(0,2fr)_minmax(0,1fr)]">
        <ComparisonCard plan={plan} shown={shown} onShow={setShown} />
        <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
          <h3 className="text-lg font-semibold text-ink">Whole-run confidence</h3>
          <p className="mt-2">
            <span className="inline-block rounded-md border border-line bg-page px-2.5 py-1 text-sm text-ink-2">Coming in Phase 2</span>
          </p>
          <p className="mt-4 text-[15px] leading-relaxed text-ink-2">
            The chance that the run's average intensity stays under a threshold, from forecast error measured by lead
            time. Not shown until it is measured: no number here is better than a guessed one.
          </p>
        </Card>
      </div>

      <PlanActions form={form} plan={plan} />
    </>
  );
}

function ComparisonCard({ plan, shown, onShow }: { plan: PlanResponse; shown: OptionKey; onShow: (k: OptionKey) => void }) {
  const rows = (["run_now", "best_window", "split"] as const).flatMap((k) => (plan.options[k] ? [plan.options[k]!] : []));
  const hasCost = rows.some((r) => r.cost_gbp != null);
  const hw = plan.hardware;
  return (
    <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
      <h3 className="text-lg font-semibold text-ink">Compare</h3>
      <p className="mt-1 text-sm text-ink-2">Savings are against running now. Select a row to draw it.</p>
      <div className="mt-4 overflow-x-auto">
        {/* Fits from md up (cells wrap); only phones scroll sideways. */}
        <table className="w-full min-w-[520px] text-[15px] md:min-w-0">
          <thead className="text-left text-sm text-ink-2">
            <tr className="border-b border-line">
              <th className="py-2 pr-3 font-medium">Option</th>
              <th className="py-2 pr-3 text-right font-medium whitespace-nowrap">Avg g</th>
              <th className="py-2 pr-3 text-right font-medium whitespace-nowrap">kgCO₂e</th>
              {hasCost && <th className="py-2 pr-3 text-right font-medium">Cost</th>}
              <th className="py-2 text-right font-medium whitespace-nowrap">vs run now</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => {
              const key = r.option as OptionKey;
              const s = r.savings_vs_run_now;
              const active = key === shown;
              return (
                <tr
                  key={key}
                  onClick={() => onShow(key)}
                  className={cn("cursor-pointer border-b border-line last:border-0", active ? "bg-brand-tint" : "hover:bg-page")}
                >
                  <td className="py-3 pr-3">
                    <button type="button" onClick={() => onShow(key)} aria-pressed={active} className={cn("text-left", active ? "font-semibold text-brand" : "text-ink")}>
                      {r.label}
                      {plan.recommended === key && <span className="block text-sm font-normal text-brand">recommended</span>}
                    </button>
                    <div className="num text-sm text-ink-2">
                      <span className="whitespace-nowrap">{fmtDayTime(r.start)} →</span> <span className="whitespace-nowrap">{fmtDayTime(r.finish)}</span>
                    </div>
                  </td>
                  <td className="num py-3 pr-3 text-right">{Math.round(r.avg_intensity)}</td>
                  <td className="num py-3 pr-3 text-right whitespace-nowrap">
                    {kg(r.emissions_kg)}
                    <div className="text-sm text-ink-2">{r.energy_kwh.toFixed(1)} kWh</div>
                  </td>
                  {hasCost && (
                    <td className="num py-3 pr-3 text-right whitespace-nowrap">
                      {r.cost_gbp == null ? "–" : gbp(r.cost_gbp)}
                      {r.price_coverage != null && r.price_coverage < 1 && (
                        <div className="text-sm text-warn" title="Share of this run's energy with a published price">
                          {Math.round(r.price_coverage * 100)}% priced
                        </div>
                      )}
                    </td>
                  )}
                  <td className="num py-3 text-right whitespace-nowrap">
                    {key === "run_now" ? (
                      <span className="text-ink-2">baseline</span>
                    ) : (
                      <>
                        <div className={s.emissions_pct > 0.5 ? "text-brand" : "text-ink"}>
                          {s.emissions_pct > 0.5 ? "−" : s.emissions_pct < -0.5 ? "+" : "±"}
                          {Math.abs(Math.round(s.emissions_pct))}% CO₂
                        </div>
                        {s.cost_gbp != null && (
                          <div className="text-sm text-ink-2">
                            {Math.abs(s.cost_gbp) < 0.005 ? "same cost" : `${gbp(Math.abs(s.cost_gbp))} ${s.cost_gbp > 0 ? "cheaper" : "dearer"}`}
                          </div>
                        )}
                      </>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="mt-4 space-y-1.5 text-sm text-ink-2">
        <p>
          <DataLabel kind="estimated" className="mr-2">{plan.power_kw.toFixed(2)} kW</DataLabel>
          GPU rated power + host overhead, estimated, not measured: {hw.gpu_count} × {hw.label} at {hw.watts_per_gpu} W (
          {hw.watts_source === "override" ? "your override" : "library rated power"}) = {hw.gpu_kw.toFixed(2)} kW
          {hw.host_watts > 0
            ? `, plus ${hw.host_watts} W host overhead × ${hw.machines} machine${hw.machines > 1 ? "s" : ""} (up to ${hw.gpus_per_machine} GPUs each) = ${hw.host_kw.toFixed(2)} kW.`
            : ". No host overhead included."}{" "}
          kWh, kgCO₂e and cost all use this total; resume overheads count as running time.
        </p>
        <p>
          {plan.prices.unavailable_reason
            ? `Cost: ${plan.prices.unavailable_reason}`
            : `Cost: ${(plan.prices.label ?? "Octopus Agile").replace(/\.$/, "")}. Prices ${plan.prices.source ?? "live"}, published to ${plan.prices.published_until ? fmtDayTime(plan.prices.published_until) : "–"}.`}
        </p>
      </div>
    </Card>
  );
}

function useCopied(): [boolean, (text: string) => void] {
  const [copied, setCopied] = useState(false);
  return [
    copied,
    (text: string) => {
      navigator.clipboard.writeText(text).then(() => {
        setCopied(true);
        setTimeout(() => setCopied(false), 1500);
      });
    },
  ];
}

function PlanActions({ form, plan }: { form: PlanForm; plan?: PlanResponse }) {
  const code = snippetFromForm(form);
  const [showCode, setShowCode] = useState(!plan); // no plan to show: lead with the code
  const [codeCopied, copyCode] = useCopied();
  const [linkCopied, copyLink] = useCopied();
  return (
    <div className="space-y-4">
      <div className="flex flex-wrap justify-end gap-3">
        <Button variant="outline" className="h-12 px-5 text-base" onClick={() => copyLink(window.location.href)}>
          {linkCopied ? <Check className="size-4 text-brand" aria-hidden /> : <Link2 className="size-4" aria-hidden />}
          {linkCopied ? "Link copied" : "Copy link"}
        </Button>
        <Button
          variant="outline"
          className="h-12 px-5 text-base font-semibold"
          onClick={() => {
            setShowCode(true);
            copyCode(code);
          }}
          aria-expanded={showCode}
        >
          {codeCopied ? <Check className="size-4 text-brand" aria-hidden /> : <Copy className="size-4" aria-hidden />}
          {codeCopied ? "Copied" : "Copy code"}
        </Button>
        {plan && (
          <Button className="h-12 px-5 text-base font-semibold" disabled title="Starting and tracking jobs arrives in Phase 2">
            Start with this plan
          </Button>
        )}
      </div>
      {showCode && (
        <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h3 className="text-lg font-semibold text-ink">The same plan from Python</h3>
            <code className="font-mono text-sm break-all text-ink-2">{INSTALL_PLAN_JOB}</code>
          </div>
          <pre className="mt-4 overflow-x-auto rounded-lg border border-line bg-page p-4 font-mono text-[14px] leading-relaxed text-ink">
            <code>{code}</code>
          </pre>
          {plan && <p className="mt-3 text-sm text-ink-2">Re-plans against the forecast at the time you run it, so results can differ from this page.</p>}
        </Card>
      )}
    </div>
  );
}

function PlannerUnavailable({ error, notConnected, form }: { error: string; notConnected: boolean; form: PlanForm }) {
  return (
    <>
      <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
        <h2 className="text-xl font-semibold text-ink">{notConnected ? "Planner not connected yet" : "Could not plan this job"}</h2>
        <p className="mt-3 text-[15px] leading-relaxed text-ink-2">
          {notConnected
            ? "The planner runs in the CAML-TC API, which this site is not connected to yet. The Grid page works without it. Until then, run the same plan from Python:"
            : error}
        </p>
        {!notConnected && <p className="mt-2 text-sm text-ink-2">Change the job on the left and update the plan, or run it from Python below.</p>}
      </Card>
      <PlanActions form={form} />
    </>
  );
}

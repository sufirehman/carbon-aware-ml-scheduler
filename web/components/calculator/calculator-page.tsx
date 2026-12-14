"use client";

import { useMemo, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Check, Link2 } from "lucide-react";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { DataLabel } from "@/components/data-label";
import type { HardwareResponse, PricesResponse } from "@/lib/api";
import { agileCost, agileMonthly, fixedCost, fixedMonthly, fmtPounds, MONTH_DAYS, totalKw, type CalcInput } from "@/lib/calculator";
import { DEFAULT_HOST_WATTS, formError, formFromQuery, MAX_WITHIN, queryFromForm, type CalcForm } from "@/lib/calculator-form";
import { REGIONS } from "@/lib/regions";
import { useJson, type JsonState } from "@/lib/snapshot";
import { fmtDayTime, fmtDuration, fmtTime } from "@/lib/format";
import { cn } from "@/lib/utils";

const inputCls = "h-12 w-full min-w-0 rounded-lg border border-line bg-surface px-3.5 text-base text-ink";
const kwh = (v: number) => (v < 10 ? v.toFixed(2) : v.toFixed(1));

function Field({ label, children, hint }: { label: string; children: React.ReactNode; hint?: React.ReactNode }) {
  return (
    <label className="grid min-w-0 gap-1.5">
      <span className="text-[15px] font-medium text-ink">{label}</span>
      {children}
      {hint && <span className="text-sm text-ink-2">{hint}</span>}
    </label>
  );
}

function Notice({ children }: { children: React.ReactNode }) {
  return <p className="rounded-xl border border-warn-line bg-warn-bg p-4 text-[15px] text-warn">{children}</p>;
}

export function CalculatorBody() {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const query = params.toString();
  const form = useMemo(() => formFromQuery(new URLSearchParams(query)), [query]);
  const hardware = useJson<HardwareResponse>("/api/hardware");
  const prices = useJson<PricesResponse>(form.tariff === "agile" ? `/api/prices?region=${form.region}` : null);

  const items = hardware.status === "ready" ? hardware.data.items.filter((i) => i.kind === "gpu") : [];
  const item = items.find((i) => i.key === form.gpu);
  const gpuWatts = form.watts ?? item?.watts ?? null;

  return (
    <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,420px)_minmax(0,1fr)]">
      <CalcFormCard
        key={query}
        initial={form}
        hardware={hardware.status === "ready" ? hardware.data : null}
        hardwareFailed={hardware.status === "error"}
        onSubmit={(f) => router.replace(`${pathname}?${queryFromForm(f)}`, { scroll: false })}
      />
      <div className="min-w-0 space-y-6">
        {gpuWatts == null ? (
          hardware.status === "error" ? (
            <Notice>The hardware library is unavailable right now. Enter your GPU&apos;s watts in the form to calculate.</Notice>
          ) : hardware.status === "ready" ? (
            <Notice>That GPU is not in the library. Pick one from the list, or enter its watts.</Notice>
          ) : (
            <Loading />
          )
        ) : (
          <Results form={form} gpuWatts={gpuWatts} wattsSource={form.watts != null ? "your input" : "rated board power, NVIDIA spec sheet"} prices={prices} />
        )}
        <ShareLink />
      </div>
    </div>
  );
}

function Loading() {
  return <div className="h-[420px] w-full animate-pulse rounded-2xl bg-page" aria-label="Loading" />;
}

/* ---------------------------------------------------------------------------------------- */

function CalcFormCard({
  initial,
  hardware,
  hardwareFailed,
  onSubmit,
}: {
  initial: CalcForm;
  hardware: HardwareResponse | null;
  hardwareFailed: boolean;
  onSubmit: (f: CalcForm) => void;
}) {
  const [f, setF] = useState<CalcForm>(initial);
  const [error, setError] = useState<string | null>(null);
  const set = <K extends keyof CalcForm>(k: K, v: CalcForm[K]) => setF((p) => ({ ...p, [k]: v }));
  const items = (hardware?.items ?? []).filter((i) => i.kind === "gpu");
  const selected = items.find((i) => i.key === f.gpu);

  return (
    <Card className="h-fit min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
      <form
        className="grid gap-5"
        onSubmit={(e) => {
          e.preventDefault();
          const problem = formError(f);
          setError(problem);
          if (!problem) onSubmit(f);
        }}
      >
        <div className="grid grid-cols-[minmax(0,1fr)_96px] gap-3">
          <Field label="GPU">
            <select className={inputCls} value={f.gpu} onChange={(e) => set("gpu", e.target.value)}>
              {items.length === 0 && <option value={f.gpu}>{hardwareFailed ? "Library unavailable" : "Loading…"}</option>}
              {items.map((i) => (
                <option key={i.key} value={i.key}>
                  {i.label} · {i.watts} W
                </option>
              ))}
            </select>
          </Field>
          <Field label="Count">
            <input className={inputCls + " num"} type="number" min={1} max={64} step={1} value={f.count} onChange={(e) => set("count", Math.round(+e.target.value))} />
          </Field>
        </div>

        <Field
          label="Watts per GPU"
          hint={selected ? `Empty uses ${selected.watts} W, the rated board power from the spec sheet. Set it lower if you power-limit the card.` : "Empty uses the library's rated board power."}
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

        <Field label="Host watts (rest of the machine)" hint={`CPU, RAM, fans and PSU losses. Estimated; the planner uses ${DEFAULT_HOST_WATTS} W. 0 leaves it out.`}>
          <input className={inputCls + " num"} type="number" min={0} max={5000} step={10} value={f.hostWatts} onChange={(e) => set("hostWatts", +e.target.value)} />
        </Field>

        <div className="grid grid-cols-2 gap-3">
          <Field label="Job length (hours)">
            <input className={inputCls + " num"} type="number" min={0.5} max={MAX_WITHIN} step={0.5} value={f.hours} onChange={(e) => set("hours", +e.target.value)} />
          </Field>
          <Field label="Finish within (hours)">
            <input className={inputCls + " num"} type="number" min={0.5} max={MAX_WITHIN} step={0.5} value={f.within} onChange={(e) => set("within", +e.target.value)} />
          </Field>
        </div>

        <Field label="Region">
          <select className={inputCls} value={f.region} onChange={(e) => set("region", Number(e.target.value))}>
            {Object.entries(REGIONS).map(([id, name]) => (
              <option key={id} value={id}>
                {name}
              </option>
            ))}
          </select>
        </Field>

        <fieldset className="grid gap-1.5">
          <legend className="mb-1.5 text-[15px] font-medium text-ink">Tariff</legend>
          <div className="grid grid-cols-2 gap-2">
            {(
              [
                ["agile", "Octopus Agile"],
                ["fixed", "Fixed p/kWh"],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                aria-pressed={f.tariff === key}
                onClick={() => set("tariff", key)}
                className={cn(
                  "h-12 rounded-lg border text-base",
                  f.tariff === key ? "border-brand bg-brand-tint font-semibold text-brand" : "border-line bg-surface text-ink",
                )}
              >
                {label}
              </button>
            ))}
          </div>
        </fieldset>
        {f.tariff === "fixed" && (
          <Field label="Your unit rate (p/kWh)" hint="From your bill: the price per kWh, not the standing charge.">
            <input
              className={inputCls + " num"}
              type="number"
              min={0}
              max={500}
              step={0.01}
              value={f.fixedP ?? ""}
              onChange={(e) => set("fixedP", e.target.value === "" ? null : +e.target.value)}
            />
          </Field>
        )}

        <Field label="For the monthly estimate: hours a day">
          <input className={inputCls + " num"} type="number" min={0.5} max={24} step={0.5} value={f.hoursPerDay} onChange={(e) => set("hoursPerDay", +e.target.value)} />
        </Field>

        {error && (
          <p className="rounded-lg border border-warn-line bg-warn-bg p-3 text-[15px] text-warn" role="alert">
            {error}
          </p>
        )}
        <Button type="submit" className="h-12 text-base font-semibold">
          Calculate
        </Button>
      </form>
    </Card>
  );
}

/* ---------------------------------------------------------------------------------------- */

type PricesState = JsonState<PricesResponse>;

function Row({ label, value, source, strong }: { label: React.ReactNode; value: string; source: React.ReactNode; strong?: boolean }) {
  return (
    <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-2 border-t border-line py-4 first:border-t-0">
      <div className="min-w-0">
        <div className="text-base text-ink">{label}</div>
        <div className="mt-1.5">{source}</div>
      </div>
      <div className={cn("num font-mono text-ink", strong ? "text-3xl font-semibold text-brand" : "text-2xl")}>{value}</div>
    </div>
  );
}

function Results({ form, gpuWatts, wattsSource, prices }: { form: CalcForm; gpuWatts: number; wattsSource: string; prices: PricesState }) {
  const input: CalcInput = { gpuWatts, count: form.count, hostWatts: form.hostWatts, hours: form.hours };
  const kw = totalKw(input);
  const energy = (
    <DataLabel kind="estimated" className="whitespace-normal">
      {form.count} × {gpuWatts} W ({wattsSource}) + {form.hostWatts} W host = {Math.round(kw * 1000)} W
    </DataLabel>
  );

  if (form.tariff === "fixed") {
    if (form.fixedP == null) return <Notice>Enter your unit rate in p/kWh to calculate.</Notice>;
    const job = fixedCost(input, form.fixedP);
    const month = fixedMonthly(kw, form.hoursPerDay, form.fixedP);
    const rate = <span className="font-mono text-[13px] text-ink-2">your input · {form.fixedP} p/kWh, excludes the standing charge</span>;
    return (
      <>
        <Card className="gap-0 rounded-2xl p-5 ring-line sm:p-7">
          <h2 className="text-xl font-semibold text-ink">This {fmtHours(form.hours, true)} job</h2>
          <div className="mt-3">
            <Row label="Energy" value={`${kwh(job.kwh)} kWh`} source={energy} />
            <Row label="Cost, whenever it runs" value={fmtPounds(job.pence)} source={rate} strong />
          </div>
          <p className="mt-2 rounded-xl border border-line bg-page p-4 text-[15px] text-ink-2">
            A fixed rate costs the same at every hour, so moving the job saves nothing. Savings need a tariff whose price changes through
            the day, such as Octopus Agile.
          </p>
        </Card>
        <Card className="gap-0 rounded-2xl p-5 ring-line sm:p-7">
          <h2 className="text-xl font-semibold text-ink">
            {fmtHours(form.hoursPerDay)} a day, for {MONTH_DAYS} days
          </h2>
          <div className="mt-3">
            <Row label="Energy" value={`${kwh(month.kwhPerDay * MONTH_DAYS)} kWh`} source={energy} />
            <Row label="Cost" value={fmtPounds(month.pence)} source={rate} strong />
          </div>
        </Card>
      </>
    );
  }

  if (prices.status === "error")
    return (
      <Notice>
        Octopus Agile prices for {REGIONS[form.region]} are unavailable right now ({prices.error}). Nothing is shown rather than old
        prices. Try again in a few minutes, or use a fixed p/kWh.
      </Notice>
    );
  if (prices.status !== "ready") return <Loading />;
  return <AgileResults form={form} input={input} kw={kw} energy={energy} prices={prices.data} />;
}

function AgileResults({
  form,
  input,
  kw,
  energy,
  prices,
}: {
  form: CalcForm;
  input: CalcInput;
  kw: number;
  energy: React.ReactNode;
  prices: PricesResponse;
}) {
  // "Now" is when these prices and inputs were last calculated; the times shown let it be checked.
  const now = useMemo(() => Date.now(), [prices, form]);
  const r = agileCost(prices.slots, input, now, form.within);
  const m = agileMonthly(prices.slots, kw, form.hoursPerDay, now);
  const live = (
    <DataLabel kind={prices.source} className="whitespace-normal">
      Octopus Agile, {prices.region} · {(prices.detail ?? "").replace(/^(live|cached) · /, "")}
    </DataLabel>
  );
  const published = r.publishedUntil ? fmtDayTime(r.publishedUntil) : null;

  return (
    <>
      <Card className="gap-0 rounded-2xl p-5 ring-line sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <h2 className="text-xl font-semibold text-ink">This {fmtHours(form.hours, true)} job</h2>
          <span className="text-[15px] text-ink-2">
            finish by {fmtDayTime(r.deadline)}
            {r.deadlineCapped && " (end of published prices)"}
          </span>
        </div>
        {r.deadlineCapped && r.now != null && (
          <p className="mt-3 rounded-xl border border-line bg-page p-4 text-[15px] text-ink-2">
            Agile prices are published up to {published}, so the search stops there rather than guessing later prices.
          </p>
        )}
        {r.now == null ? (
          <div className="mt-4">
            <Notice>
              Prices are only published up to {published ?? "a few hours ahead"}, which is too soon for a {fmtHours(form.hours, true)} job. Shorten
              the job, or check back after Octopus publishes tomorrow&apos;s prices (usually in the afternoon, UK time).
            </Notice>
          </div>
        ) : (
          <div className="mt-3">
            <Row label="Energy" value={`${kwh(r.kwh)} kWh`} source={energy} />
            <Row
              label={`Start now (${fmtTime(r.now.start)}–${fmtTime(r.now.end)})`}
              value={fmtPounds(r.now.pence)}
              source={
                <span className="flex flex-wrap items-center gap-2">
                  {live}
                  <span className="font-mono text-[13px] text-ink-2">avg {r.now.avgPrice.toFixed(2)} p/kWh</span>
                </span>
              }
            />
            {r.cheapest ? (
              <>
                <Row
                  label={`Cheapest start: ${fmtDayTime(r.cheapest.start)}–${fmtTime(r.cheapest.end)}`}
                  value={fmtPounds(r.cheapest.pence)}
                  source={
                    <span className="flex flex-wrap items-center gap-2">
                      {live}
                      <span className="font-mono text-[13px] text-ink-2">avg {r.cheapest.avgPrice.toFixed(2)} p/kWh</span>
                    </span>
                  }
                />
                <Row
                  label="Saved against starting now"
                  value={fmtPounds(r.savedPence ?? 0)}
                  source={<span className="font-mono text-[13px] text-ink-2">start now minus cheapest start, same job</span>}
                  strong
                />
              </>
            ) : (
              <Notice>No start before the deadline fits the published prices. Give it longer to finish.</Notice>
            )}
          </div>
        )}
      </Card>

      <Card className="gap-0 rounded-2xl p-5 ring-line sm:p-7">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <h2 className="text-xl font-semibold text-ink">
            {fmtHours(form.hoursPerDay)} a day, for {MONTH_DAYS} days
          </h2>
          <DataLabel kind="estimated">from published prices</DataLabel>
        </div>
        {m == null ? (
          <div className="mt-4">
            <Notice>No published prices to estimate from.</Notice>
          </div>
        ) : (
          <>
            <div className="mt-3">
              <Row label="Energy" value={`${kwh(m.kwhPerDay * MONTH_DAYS)} kWh`} source={energy} />
              <Row
                label="Run at any time of day"
                value={fmtPounds(m.anyTimePence)}
                source={<span className="font-mono text-[13px] text-ink-2">average of the published prices from now</span>}
              />
              {m.cheapestPence != null && m.cheapestWindow ? (
                <Row
                  label={`Run in the cheapest ${fmtHours(form.hoursPerDay)} each day`}
                  value={fmtPounds(m.cheapestPence)}
                  source={
                    <span className="font-mono text-[13px] text-ink-2">
                      priced like {fmtDayTime(m.cheapestWindow.start)}–{fmtTime(m.cheapestWindow.end)}, the cheapest window published
                    </span>
                  }
                  strong
                />
              ) : (
                <Notice>
                  Fewer than {fmtHours(form.hoursPerDay)} of prices are published, so there is no cheapest daily window to show yet.
                </Notice>
              )}
            </div>
            <p className="mt-2 text-sm leading-relaxed text-ink-2">
              Estimate: assumes every day is priced like the {fmtDuration(m.basisHours * 3_600_000)} of Agile prices published now, and
              that the GPUs draw their full rated power. Agile changes daily, so real months will differ.
            </p>
          </>
        )}
      </Card>

      <p className="text-sm leading-relaxed text-ink-2">{prices.label}</p>
    </>
  );
}

/** fmtHours(3) = "3 hours"; fmtHours(3, true) = "3-hour", as in "a 3-hour job". */
function fmtHours(h: number, adjective = false): string {
  if (adjective) return `${h}-hour`;
  return h === 1 ? "1 hour" : `${h} hours`;
}

function ShareLink() {
  const [copied, setCopied] = useState(false);
  return (
    <div className="flex justify-end">
      <Button
        variant="outline"
        className="h-12 px-5 text-base"
        onClick={() =>
          navigator.clipboard.writeText(window.location.href).then(() => {
            setCopied(true);
            setTimeout(() => setCopied(false), 1500);
          })
        }
      >
        {copied ? <Check className="size-4 text-brand" aria-hidden /> : <Link2 className="size-4" aria-hidden />}
        {copied ? "Link copied" : "Copy link to this result"}
      </Button>
    </div>
  );
}

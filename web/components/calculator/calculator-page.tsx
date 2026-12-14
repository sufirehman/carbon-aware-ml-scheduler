"use client";

import { useMemo, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Check, Link2 } from "lucide-react";
import { track } from "@vercel/analytics";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { DataLabel } from "@/components/data-label";
import type { HardwareResponse, PricesResponse } from "@/lib/api";
import {
  agileCost,
  fixedCost,
  fixedMonthly,
  fmtPounds,
  historyMonthly,
  limitedKw,
  MONTH_DAYS,
  nextDayPending,
  totalKw,
  type CalcInput,
} from "@/lib/calculator";
import type { PriceHistory } from "@/lib/server/prices";
import { DEFAULT_HOST_WATTS, formError, formFromQuery, MAX_WITHIN, queryFromForm, type CalcForm } from "@/lib/calculator-form";
import { REGIONS } from "@/lib/regions";
import { useJson, type JsonState } from "@/lib/snapshot";
import { fmtDayTime, fmtTime } from "@/lib/format";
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
  const agile = form.tariff === "agile";
  const prices = useJson<PricesResponse>(agile ? `/api/prices?region=${form.region}` : null);
  const history = useJson<PriceHistory>(agile ? `/api/prices/history?region=${form.region}` : null);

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
        onSubmit={(f) => {
          track("calculator_run", { tariff: f.tariff });
          router.replace(`${pathname}?${queryFromForm(f)}`, { scroll: false });
        }}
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
          <Results
            form={form}
            gpuWatts={gpuWatts}
            wattsSource={form.watts != null ? "your input" : `rated board power, ${item?.vendor ?? "vendor"} spec sheet`}
            prices={prices}
            history={history}
          />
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

        <Field label="Power limit what-if (% of rated power)" hint="Optional, e.g. 70. Empty for no limit.">
          <input
            className={inputCls + " num"}
            type="number"
            min={10}
            max={99}
            step={1}
            value={f.limitPct ?? ""}
            placeholder="no limit"
            onChange={(e) => set("limitPct", e.target.value === "" ? null : Math.round(+e.target.value))}
          />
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
type HistoryState = JsonState<PriceHistory>;

const caption = (text: React.ReactNode) => <span className="font-mono text-[13px] text-ink-2">{text}</span>;

/** Width of each value column when full power and a power limit are compared side by side. */
const COL = "w-28 sm:w-36 shrink-0 text-right";

/** One result line. `value` is one figure, or two (at full power, at the power limit) side by side. */
function Row({ label, value, source, strong }: { label: React.ReactNode; value: string | [string, string]; source: React.ReactNode; strong?: boolean }) {
  const cls = cn("num font-mono text-ink", strong ? "font-semibold text-brand" : "", Array.isArray(value) ? "text-xl sm:text-2xl" : strong ? "text-3xl" : "text-2xl");
  return (
    <div className="border-t border-line py-4 first:border-t-0">
      <div className="flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
        <div className="min-w-0 text-base text-ink">{label}</div>
        {Array.isArray(value) ? (
          <div className="ml-auto flex gap-3">
            <div className={cn(cls, COL, strong ? "text-ink" : "")}>{value[0]}</div>
            <div className={cn(cls, COL)}>{value[1]}</div>
          </div>
        ) : (
          <div className={cls}>{value}</div>
        )}
      </div>
      <div className="mt-1.5">{source}</div>
    </div>
  );
}

/** Column headings over two-value rows. */
function CompareHeads({ limitPct }: { limitPct: number }) {
  return (
    <div className="mt-4 flex justify-end gap-3 text-sm font-medium text-ink-2">
      <span className={COL}>At full power</span>
      <span className={cn(COL, "text-brand")}>At {limitPct}% limit</span>
    </div>
  );
}

function LimitWarning() {
  return (
    <p className="mt-3 rounded-xl border border-warn-line bg-warn-bg p-4 text-[15px] text-warn">
      Assumes the job takes the same time; real speed impact varies by card and workload. Measure before relying on it.
    </p>
  );
}

/** The capped draw, as a source label: "2 × 575 W × 70% + 150 W host = 955 W". */
function LimitDraw({ input, limitPct }: { input: Pick<CalcInput, "gpuWatts" | "count" | "hostWatts">; limitPct: number }) {
  return (
    <DataLabel kind="estimated" className="inline whitespace-normal leading-7 box-decoration-clone">
      {input.count} × {input.gpuWatts} W × {limitPct}% + {input.hostWatts} W host = {Math.round(limitedKw(input, limitPct) * 1000)} W
    </DataLabel>
  );
}

function ResultCard({ title, aside, children }: { title: React.ReactNode; aside?: React.ReactNode; children: React.ReactNode }) {
  return (
    <Card className="gap-0 rounded-2xl p-5 ring-line sm:p-7">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <h2 className="text-xl font-semibold text-ink">{title}</h2>
        {aside}
      </div>
      {children}
    </Card>
  );
}

function Results({
  form,
  gpuWatts,
  wattsSource,
  prices,
  history,
}: {
  form: CalcForm;
  gpuWatts: number;
  wattsSource: string;
  prices: PricesState;
  history: HistoryState;
}) {
  const input: CalcInput = { gpuWatts, count: form.count, hostWatts: form.hostWatts, hours: form.hours };
  const kw = totalKw(input);
  const energy = (
    <DataLabel kind="estimated" className="inline whitespace-normal leading-7 box-decoration-clone">
      {form.count} × {gpuWatts} W ({wattsSource}) + {form.hostWatts} W host = {Math.round(kw * 1000)} W
    </DataLabel>
  );

  if (form.tariff === "fixed") {
    if (form.fixedP == null) return <Notice>Enter your unit rate in p/kWh to calculate.</Notice>;
    const job = fixedCost(input, form.fixedP);
    const month = fixedMonthly(kw, form.hoursPerDay, form.fixedP);
    const limited = form.limitPct != null ? fixedMonthly(limitedKw(input, form.limitPct), form.hoursPerDay, form.fixedP) : null;
    const rate = caption(`your input · ${form.fixedP} p/kWh, excludes the standing charge`);
    return (
      <>
        <ResultCard title={`This ${fmtHours(form.hours, true)} job`}>
          <div className="mt-3">
            <Row label="Energy" value={`${kwh(job.kwh)} kWh`} source={energy} />
            <Row label="Cost, whenever it runs" value={fmtPounds(job.pence)} source={rate} strong />
          </div>
          <p className="mt-2 rounded-xl border border-line bg-page p-4 text-[15px] text-ink-2">
            A fixed rate costs the same at every hour, so moving the job saves nothing. Savings need a tariff whose price changes through
            the day, such as Octopus Agile.
          </p>
        </ResultCard>
        <ResultCard title={`${fmtHours(form.hoursPerDay)} a day, for ${MONTH_DAYS} days`}>
          {limited ? (
            <>
              <LimitWarning />
              <CompareHeads limitPct={form.limitPct!} />
              <div className="mt-1">
                <Row
                  label="Energy"
                  value={[`${kwh(month.kwhPerDay * MONTH_DAYS)} kWh`, `${kwh(limited.kwhPerDay * MONTH_DAYS)} kWh`]}
                  source={
                    <span className="flex flex-col items-start gap-1.5">
                      {energy}
                      <LimitDraw input={input} limitPct={form.limitPct!} />
                    </span>
                  }
                />
                <Row label="Cost per month" value={[fmtPounds(month.pence), fmtPounds(limited.pence)]} source={rate} strong />
                <Row
                  label="Cost per year"
                  value={[fmtPounds((month.pence * 365) / MONTH_DAYS), fmtPounds((limited.pence * 365) / MONTH_DAYS)]}
                  source={caption("the same daily cost over 365 days")}
                  strong
                />
              </div>
            </>
          ) : (
            <div className="mt-3">
              <Row label="Energy" value={`${kwh(month.kwhPerDay * MONTH_DAYS)} kWh`} source={energy} />
              <Row label="Cost" value={fmtPounds(month.pence)} source={rate} strong />
            </div>
          )}
        </ResultCard>
        {form.limitPct != null && (
          <PowerLimitCard input={input} limitPct={form.limitPct} fullPence={job.pence} costLabel="Cost, whenever it runs" rate={rate} />
        )}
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
  return <AgileResults form={form} input={input} kw={kw} energy={energy} prices={prices.data} history={history} />;
}

function AgileResults({
  form,
  input,
  kw,
  energy,
  prices,
  history,
}: {
  form: CalcForm;
  input: CalcInput;
  kw: number;
  energy: React.ReactNode;
  prices: PricesResponse;
  history: HistoryState;
}) {
  // "Now" is when these prices and inputs were last calculated; the times shown let it be checked.
  const now = useMemo(() => Date.now(), [prices, form]);
  const r = agileCost(prices.slots, input, now, form.within);
  const live = (
    <DataLabel kind={prices.source} className="inline whitespace-normal leading-7 box-decoration-clone">
      Octopus Agile, {prices.region} · {(prices.detail ?? "").replace(/^(live|cached) · /, "")}
    </DataLabel>
  );
  const withAvg = (avg: number) => (
    <span className="flex flex-wrap items-center gap-2">
      {live}
      {caption(`avg ${avg.toFixed(2)} p/kWh`)}
    </span>
  );
  const published = r.publishedUntil ? fmtDayTime(r.publishedUntil) : null;
  const tomorrowPending = r.publishedUntil != null && nextDayPending(r.publishedUntil, now);

  return (
    <>
      <ResultCard
        title={`This ${fmtHours(form.hours, true)} job`}
        aside={
          <span className="text-[15px] text-ink-2">
            finish by {fmtDayTime(r.deadline)}
            {r.deadlineCapped && " (end of published prices)"}
          </span>
        }
      >
        {r.deadlineCapped && r.now != null && (
          <p className="mt-3 rounded-xl border border-line bg-page p-4 text-[15px] text-ink-2">
            Agile prices are published up to {published}, so the search stops there rather than guessing later prices.
            {tomorrowPending &&
              " Tomorrow's prices, which usually include the cheapest overnight hours, are typically published in the afternoon. Check again then: the result may improve."}
          </p>
        )}
        {r.now == null ? (
          <div className="mt-4">
            <Notice>
              Prices are only published up to {published ?? "a few hours ahead"}, which is too soon for a {fmtHours(form.hours, true)} job.
              Shorten the job, or check back after Octopus publishes tomorrow&apos;s prices (typically in the afternoon, UK time).
            </Notice>
          </div>
        ) : (
          <div className="mt-3">
            <Row label="Energy" value={`${kwh(r.kwh)} kWh`} source={energy} />
            <Row label={`Start now (${fmtTime(r.now.start)}–${fmtTime(r.now.end)})`} value={fmtPounds(r.now.pence)} source={withAvg(r.now.avgPrice)} />
            {r.cheapest ? (
              <>
                <Row
                  label={`Cheapest start: ${fmtDayTime(r.cheapest.start)}–${fmtTime(r.cheapest.end)}`}
                  value={fmtPounds(r.cheapest.pence)}
                  source={withAvg(r.cheapest.avgPrice)}
                />
                <Row
                  label="Saved against starting now"
                  value={fmtPounds(r.savedPence ?? 0)}
                  source={caption("start now minus cheapest start, same job")}
                  strong
                />
              </>
            ) : (
              <Notice>No start before the deadline fits the published prices. Give it longer to finish.</Notice>
            )}
          </div>
        )}
      </ResultCard>

      <HistoryCard form={form} input={input} energy={energy} history={history} />

      {form.limitPct != null && r.now != null && (
        <PowerLimitCard
          input={input}
          limitPct={form.limitPct}
          fullPence={(r.cheapest ?? r.now).pence}
          costLabel={r.cheapest ? `Cost at the cheapest start (${fmtDayTime(r.cheapest.start)})` : "Cost starting now"}
          rate={live}
        />
      )}

      <p className="text-sm leading-relaxed text-ink-2">{prices.label}</p>
    </>
  );
}

function HistoryCard({ form, input, energy, history }: { form: CalcForm; input: CalcInput; energy: React.ReactNode; history: HistoryState }) {
  const kw = totalKw(input);
  const capKw = form.limitPct != null ? limitedKw(input, form.limitPct) : null;
  const m = useMemo(
    () => (history.status === "ready" ? historyMonthly(history.data.slots, kw, form.hoursPerDay) : null),
    [history, kw, form.hoursPerDay],
  );
  const ml = useMemo(
    () => (history.status === "ready" && capKw != null ? historyMonthly(history.data.slots, capKw, form.hoursPerDay) : null),
    [history, capKw, form.hoursPerDay],
  );
  const title = `${fmtHours(form.hoursPerDay)} a day, for ${MONTH_DAYS} days`;
  if (history.status === "error")
    return (
      <ResultCard title={title}>
        <div className="mt-4">
          <Notice>Past Agile prices for {REGIONS[form.region]} are unavailable right now ({history.error}), so there is no monthly estimate.</Notice>
        </div>
      </ResultCard>
    );
  if (history.status !== "ready") return <Loading />;
  if (m == null)
    return (
      <ResultCard title={title}>
        <div className="mt-4">
          <Notice>Octopus returned no complete days of past prices for {REGIONS[form.region]}, so there is no monthly estimate.</Notice>
        </div>
      </ResultCard>
    );

  const src = (
    <DataLabel kind="actual" className="inline whitespace-normal leading-7 box-decoration-clone">
      Octopus Agile, {history.data.region} · {fmtDate(m.first)} to {fmtDate(m.last)}
    </DataLabel>
  );
  return (
    <ResultCard title={title} aside={<span className="text-[15px] text-ink-2">based on your region&apos;s last 30 days of Agile prices</span>}>
      {m.days.length < MONTH_DAYS && (
        <p className="mt-3 rounded-xl border border-line bg-page p-4 text-[15px] text-ink-2">
          Octopus returned {m.days.length} complete days, not {MONTH_DAYS}; the figures are scaled up from those days.
        </p>
      )}
      {ml && form.limitPct != null ? (
        <>
          <LimitWarning />
          <CompareHeads limitPct={form.limitPct} />
          <div className="mt-1">
            <Row
              label="Energy"
              value={[`${kwh(m.kwhPerDay * MONTH_DAYS)} kWh`, `${kwh(ml.kwhPerDay * MONTH_DAYS)} kWh`]}
              source={
                <span className="flex flex-col items-start gap-1.5">
                  {energy}
                  <LimitDraw input={input} limitPct={form.limitPct} />
                </span>
              }
            />
            <Row label="At each day's average price" value={[fmtPounds(m.avgMonthPence), fmtPounds(ml.avgMonthPence)]} source={src} />
            <Row
              label={`In each day's cheapest ${fmtHours(form.hoursPerDay, true)} block`}
              value={[fmtPounds(m.cheapestMonthPence), fmtPounds(ml.cheapestMonthPence)]}
              source={src}
            />
            <Row
              label="Difference per month"
              value={[fmtPounds(m.monthDiffPence), fmtPounds(ml.monthDiffPence)]}
              source={caption("average price minus cheapest block, per 30 days")}
              strong
            />
            <Row
              label="Difference per year"
              value={[fmtPounds(m.yearDiffPence), fmtPounds(ml.yearDiffPence)]}
              source={caption("the same daily difference over 365 days")}
              strong
            />
          </div>
        </>
      ) : (
        <div className="mt-3">
          <Row label="Energy" value={`${kwh(m.kwhPerDay * MONTH_DAYS)} kWh`} source={energy} />
          <Row label="At each day's average price" value={fmtPounds(m.avgMonthPence)} source={src} />
          <Row label={`In each day's cheapest ${fmtHours(form.hoursPerDay, true)} block`} value={fmtPounds(m.cheapestMonthPence)} source={src} />
          <Row label="Difference per month" value={fmtPounds(m.monthDiffPence)} source={caption("average price minus cheapest block, per 30 days")} strong />
          <Row label="Difference per year" value={fmtPounds(m.yearDiffPence)} source={caption("the same daily difference over 365 days")} strong />
        </div>
      )}
      <p className="mt-2 text-sm leading-relaxed text-ink-2">
        Estimate, based on your region&apos;s last 30 days of Agile prices: each day&apos;s cheapest block is one unbroken run inside
        that UK day (midnight to midnight), and the GPUs draw their full rated power. Past prices don&apos;t fix future ones; winter
        and summer differ.
      </p>
    </ResultCard>
  );
}

function PowerLimitCard({
  input,
  limitPct,
  fullPence,
  costLabel,
  rate,
}: {
  input: CalcInput;
  limitPct: number;
  fullPence: number;
  costLabel: string;
  rate: React.ReactNode;
}) {
  const full = totalKw(input);
  const capped = limitedKw(input, limitPct);
  // Same hours and same start, so cost scales with power.
  const cappedPence = (fullPence * capped) / full;
  const draw = <LimitDraw input={input} limitPct={limitPct} />;
  return (
    <ResultCard title={`What if you power-limit the GPUs to ${limitPct}%?`} aside={<DataLabel kind="estimated">what-if</DataLabel>}>
      <LimitWarning />
      <div className="mt-3">
        <Row label="Energy at the limit" value={`${kwh(capped * input.hours)} kWh`} source={draw} />
        <Row label={`${costLabel}, at the limit`} value={fmtPounds(cappedPence)} source={rate} />
        <Row
          label="Difference against no limit"
          value={fmtPounds(fullPence - cappedPence)}
          source={caption(`${kwh(full * input.hours)} kWh without a limit; the host draw is unchanged`)}
          strong
        />
      </div>
    </ResultCard>
  );
}

const dateFmt = new Intl.DateTimeFormat("en-GB", { day: "numeric", month: "short", timeZone: "UTC" });
/** "2026-12-01" -> "1 Dec". */
const fmtDate = (d: string) => dateFmt.format(new Date(`${d}T00:00:00Z`));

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

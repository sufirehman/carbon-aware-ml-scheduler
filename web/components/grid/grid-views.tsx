"use client";

import { useMemo } from "react";
import { ArrowDown, ArrowRight, ArrowUp } from "lucide-react";
import { Card } from "@/components/ui/card";
import { DataLabel } from "@/components/data-label";
import { IntensityChart, type Highlight } from "@/components/charts/intensity-chart";
import { cleanestWindow, slotValue, useGridSnapshot, type GridView } from "@/lib/snapshot";
import { fmtAge, fmtDateTime, fmtDayTime, fmtDuration, fmtG, fmtTime } from "@/lib/format";
import { cn } from "@/lib/utils";

/* ---------- shared bits ---------- */

/** Provenance caption for the whole snapshot. */
export function SnapshotSource({ view }: { view: GridView }) {
  const updated = `fetched ${fmtTime(view.fetchedAt)} (${fmtAge(view.ageMs)})`;
  return (
    <span className="flex flex-wrap items-center gap-2 text-sm text-ink-2">
      {view.stale ? <DataLabel kind="cached">{updated}</DataLabel> : <DataLabel kind="forecast">{updated}</DataLabel>}
      <span>{view.snapshot.signal} · {view.snapshot.region}</span>
    </span>
  );
}

function Trend({ view }: { view: GridView }) {
  const now = view.current?.value;
  const later = view.slots[2] ? slotValue(view.slots[2]) : null; // about 1h ahead
  if (now == null || later == null) return null;
  const diff = later - now;
  const [Icon, word, cls] =
    Math.abs(diff) < 5 ? [ArrowRight, "steady", "text-ink-2"] : diff < 0 ? [ArrowDown, "falling", "text-brand"] : [ArrowUp, "rising", "text-danger"];
  return (
    <span className={cn("inline-flex items-center gap-1 font-mono text-base", cls)} title="Forecast for the next hour">
      <Icon className="size-4" aria-hidden />
      {word}
    </span>
  );
}

/** Shown instead of a chart when no slot of the newest forecast is still ahead. Never time-shifted data. */
export function LiveDataUnavailable({ view, height = 280 }: { view: GridView; height?: number }) {
  return (
    <div
      role="status"
      className="grid w-full place-items-center rounded-xl border border-warn-line bg-warn-bg p-6 text-center"
      style={{ minHeight: height }}
    >
      <div>
        <div className="text-lg font-semibold text-warn">Live data unavailable</div>
        <div className="mt-1 text-[15px] text-warn">
          Last forecast from <span className="num">{fmtDateTime(view.fetchedAt)}</span>
        </div>
      </div>
    </div>
  );
}

function Loading({ height = 280 }: { height?: number }) {
  return <div className="w-full animate-pulse rounded-xl bg-page" style={{ height }} aria-label="Loading grid data" />;
}

function SnapshotError({ error }: { error: string }) {
  return (
    <p className="rounded-xl border border-warn-line bg-warn-bg p-4 text-[15px] text-warn">
      Grid data unavailable ({error}).
    </p>
  );
}

function useClean(view: GridView | null, hours: number): Highlight | null {
  return useMemo(() => {
    if (!view) return null;
    const w = cleanestWindow(view, hours);
    return w ? { start: w.start, end: w.end, label: `Cleanest ${hours}h · ${Math.round(w.avg)} g` } : null;
  }, [view, hours]);
}

/** Average over the first `hours` of the forecast: the "run now" baseline. */
function runNowAvg(view: GridView, hours: number): number | null {
  const vals = view.slots.slice(0, Math.ceil(hours * 2)).map(slotValue);
  if (!vals.length || vals.some((v) => v == null)) return null;
  return (vals as number[]).reduce((a, b) => a + b, 0) / vals.length;
}

/* ---------- Grid page ---------- */

const BLOCKS = [1, 4, 8, 12];

export function GridPageBody() {
  const state = useGridSnapshot();
  const view = state.status === "ready" ? state.view : null;
  const highlight = useClean(view, 4);

  if (state.status === "error") return <SnapshotError error={state.error} />;

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_340px]">
        <Card className="gap-0 rounded-2xl p-7 ring-line">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div className="text-[15px] text-ink-2">Grid now · {view?.snapshot.region ?? "GB"}</div>
              <div className="mt-1 flex items-baseline gap-3">
                <span className="num text-4xl font-semibold text-ink">{view ? fmtG(view.current?.value) : "–"}</span>
                <span className="num text-base text-ink-2">gCO₂/kWh</span>
                {view && <Trend view={view} />}
              </div>
            </div>
            {view && <SnapshotSource view={view} />}
          </div>
          <div className="mt-6">
            {view && view.slots.length === 0 ? (
              <LiveDataUnavailable view={view} height={320} />
            ) : view ? (
              <IntensityChart
                slots={view.slots}
                now={view.now}
                highlight={highlight}
                height={320}
                ariaLabel="Average carbon intensity forecast for the next 48 hours, with the cleanest 4-hour window in the next 24 hours shaded"
              />
            ) : (
              <Loading height={320} />
            )}
          </div>
          {view?.slots.length !== 0 && (
            <p className="mt-3 text-sm text-ink-2">
              48-hour forecast of average carbon intensity. Dashed line: now. Shaded: cleanest 4h block in the next 24h. Hover for
              each half hour.
            </p>
          )}
        </Card>

        <Card className="gap-0 rounded-2xl p-7 ring-line">
          <h2 className="text-lg font-semibold text-ink">Best times, next 24h</h2>
          <p className="mt-1 text-sm text-ink-2">Lowest-average blocks · forecast</p>
          <ul className="mt-5 divide-y divide-line">
            {BLOCKS.map((h) => {
              const w = view ? cleanestWindow(view, h) : null;
              const base = view ? runNowAvg(view, h) : null;
              const pct = w && base ? ((base - w.avg) / base) * 100 : null;
              return (
                <li key={h} className="flex items-center justify-between gap-3 py-3.5">
                  <div>
                    <div className="num text-[15px] text-ink">{h}h block</div>
                    <div className="num text-sm text-ink-2">{w ? `${fmtDayTime(w.start)}–${fmtTime(w.end)}` : "–"}</div>
                  </div>
                  <div className="text-right">
                    <div className="num text-[15px] font-semibold text-ink">{w ? `${Math.round(w.avg)} g` : "–"}</div>
                    <div className="num text-sm text-brand" title="Saving against starting now">
                      {pct != null && pct >= 0.5 ? `−${Math.round(pct)}% vs now` : pct != null ? "start now" : ""}
                    </div>
                  </div>
                </li>
              );
            })}
          </ul>
        </Card>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <Card className="gap-0 rounded-2xl p-7 ring-line">
          <h2 className="text-lg font-semibold text-ink">Generation mix</h2>
          <p className="mt-1 flex flex-wrap items-center gap-2 text-sm text-ink-2">
            <span>GB national · NESO · share of generation</span>
            {view?.snapshot.generation_mix && (
              <DataLabel kind={view.stale ? "cached" : "live"}>at {fmtDateTime(view.fetchedAt)}</DataLabel>
            )}
          </p>
          {view?.snapshot.generation_mix ? (
            <ul className="mt-5 space-y-2.5">
              {Object.entries(view.snapshot.generation_mix)
                .filter(([, v]) => v > 0)
                .sort((a, b) => b[1] - a[1])
                .map(([fuel, pct]) => (
                  <li key={fuel} className="grid grid-cols-[88px_1fr_56px] items-center gap-3 text-[15px]">
                    <span className="text-ink capitalize">{fuel}</span>
                    <span className="h-2.5 rounded-full bg-page">
                      <span className="block h-2.5 rounded-full bg-ink-2" style={{ width: `${Math.min(100, pct)}%` }} />
                    </span>
                    <span className="num text-right text-ink">{pct.toFixed(1)}%</span>
                  </li>
                ))}
            </ul>
          ) : (
            <p className="mt-5 text-[15px] text-ink-2">{view ? "Not logged with this forecast." : "Loading…"}</p>
          )}
        </Card>

        <Card className="gap-0 rounded-2xl p-7 ring-line">
          <h2 className="text-lg font-semibold text-ink">Half-hourly data</h2>
          <p className="mt-1 text-sm text-ink-2">The forecast behind the chart, as a table.</p>
          {view && (
            <details className="mt-4">
              <summary className="cursor-pointer text-[15px] font-medium text-brand">Show {view.slots.length} slots</summary>
              <div className="mt-3 max-h-80 overflow-y-auto rounded-lg border border-line">
                <table className="w-full text-sm">
                  <thead className="sticky top-0 bg-page text-left text-ink-2">
                    <tr>
                      <th className="px-3 py-2 font-medium">Slot (UK time)</th>
                      <th className="px-3 py-2 text-right font-medium">gCO₂/kWh</th>
                      <th className="px-3 py-2 font-medium">Type</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line">
                    {view.slots.map((s) => (
                      <tr key={s.from}>
                        <td className="num px-3 py-1.5">{fmtDayTime(s.from)}–{fmtTime(s.to)}</td>
                        <td className="num px-3 py-1.5 text-right">{fmtG(slotValue(s))}</td>
                        <td className="px-3 py-1.5 text-ink-2">{s.actual != null ? "actual" : "forecast"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          )}
        </Card>
      </div>
    </div>
  );
}

/* ---------- Home: grid now + next clean window + 48h strip ---------- */

export function HomeGridCard() {
  const state = useGridSnapshot();
  const view = state.status === "ready" ? state.view : null;
  const highlight = useClean(view, 4);
  const clean = view ? cleanestWindow(view, 4) : null;

  return (
    <Card className="gap-0 rounded-2xl p-7 ring-line">
      {state.status === "error" ? (
        <SnapshotError error={state.error} />
      ) : (
        <>
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div className="text-[15px] text-ink-2">Grid now · {view?.snapshot.region ?? "GB"}</div>
              <div className="mt-1 flex items-baseline gap-3">
                <span className="num text-4xl font-semibold text-ink">{view ? fmtG(view.current?.value) : "–"}</span>
                <span className="num text-2xl font-semibold text-ink">g</span>
                {view && <Trend view={view} />}
              </div>
            </div>
            <div className="text-right">
              <div className="text-[15px] text-ink-2">Next clean window starts in</div>
              <div className="num mt-1 text-4xl font-semibold text-brand">
                {clean ? (clean.start <= (view?.now ?? 0) ? "now" : fmtDuration(clean.start - (view?.now ?? 0))) : "–"}
              </div>
              <div className="num text-[15px] text-ink-2">
                {clean ? `${fmtTime(clean.start)}–${fmtTime(clean.end)} · ${Math.round(clean.avg)} g` : ""}
              </div>
            </div>
          </div>
          <div className="mt-4">
            {view && view.slots.length === 0 ? (
              <LiveDataUnavailable view={view} height={220} />
            ) : view ? (
              <IntensityChart
                slots={view.slots}
                now={view.now}
                highlight={highlight}
                compact
                height={220}
                ariaLabel="48-hour carbon intensity strip with the next clean 4-hour window shaded"
              />
            ) : (
              <Loading height={220} />
            )}
          </div>
          {view && (
            <div className="mt-3">
              <SnapshotSource view={view} />
            </div>
          )}
        </>
      )}
    </Card>
  );
}

/* ---------- Landing hero card ---------- */

export function LandingGridCard() {
  const state = useGridSnapshot();
  const view = state.status === "ready" ? state.view : null;
  const highlight = useClean(view, 4);
  const clean = view ? cleanestWindow(view, 4) : null;
  const base = view ? runNowAvg(view, 4) : null;
  const pct = clean && base ? ((base - clean.avg) / base) * 100 : null;

  return (
    <Card className="gap-0 rounded-2xl p-6 shadow-[0_12px_32px_-12px_rgba(11,18,32,0.12)] ring-line">
      <div className="flex items-center justify-between gap-3">
        <div className="text-[15px] font-semibold text-ink">GB grid · next 48 hours</div>
        {view && <DataLabel kind={view.stale ? "cached" : "forecast"}>{fmtTime(view.fetchedAt)}</DataLabel>}
      </div>
      {state.status === "error" ? (
        <div className="mt-4">
          <SnapshotError error={state.error} />
        </div>
      ) : (
        <>
          <div className="mt-4 flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="text-sm text-ink-2">Now</div>
              <div className="flex items-baseline gap-2">
                <span className="num text-5xl font-semibold text-ink">{view ? fmtG(view.current?.value) : "–"}</span>
                <span className="num text-sm text-ink-2">gCO₂/kWh</span>
              </div>
            </div>
            {clean && (
              <div className="rounded-lg border border-brand-line bg-brand-tint px-4 py-2.5">
                <div className="text-[13px] text-brand">Cleanest 4h window, next 24h</div>
                <div className="num text-[15px] font-medium text-ink">
                  {fmtTime(clean.start)}–{fmtTime(clean.end)} · {Math.round(clean.avg)} g
                  {pct != null && pct >= 0.5 ? ` · −${Math.round(pct)}% vs now` : ""}
                </div>
              </div>
            )}
          </div>
          <div className="mt-4">
            {view && view.slots.length === 0 ? (
              <LiveDataUnavailable view={view} height={230} />
            ) : view ? (
              <IntensityChart
                slots={view.slots}
                now={view.now}
                highlight={highlight}
                compact
                height={230}
                ariaLabel="GB carbon intensity forecast for the next 48 hours"
              />
            ) : (
              <Loading height={230} />
            )}
          </div>
          <p className="mt-2 text-[13px] text-ink-2">Average intensity (NESO) · shaded: cleanest 4h window</p>
        </>
      )}
    </Card>
  );
}

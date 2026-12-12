"use client";

import { useMemo, useState } from "react";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Card } from "@/components/ui/card";
import { DataLabel } from "@/components/data-label";
import { ChartLegend, domainOf, IntensityChart } from "@/components/charts/intensity-chart";
import { PriceChart } from "@/components/charts/price-chart";
import { CleanHoursHeatmap, HeatmapTable } from "@/components/charts/heatmap-chart";
import { RegionPicker } from "@/components/grid/region-picker";
import { LiveDataUnavailable, SnapshotSource, Trend } from "@/components/grid/grid-views";
import type { HeatmapResponse, PricesResponse } from "@/lib/api";
import { bestTimes, CLEAN_BLOCK_HOURS, slotValue } from "@/lib/grid-math";
import { parsePostcode, parseRegion } from "@/lib/regions";
import { cleanestWindow, useGridSnapshot, useJson, type GridView, type RegionalSnapshot } from "@/lib/snapshot";
import { fmtDateTime, fmtDayTime, fmtG, fmtTime } from "@/lib/format";
import { cn } from "@/lib/utils";

function Loading({ height }: { height: number }) {
  return <div className="w-full animate-pulse rounded-xl bg-page" style={{ height }} aria-label="Loading" />;
}

function Notice({ children, tone = "warn" }: { children: React.ReactNode; tone?: "warn" | "muted" }) {
  return (
    <p
      className={cn(
        "rounded-xl border p-4 text-[15px]",
        tone === "warn" ? "border-warn-line bg-warn-bg text-warn" : "border-line bg-page text-ink-2",
      )}
    >
      {children}
    </p>
  );
}

/** Average over the first `hours` of the forecast from now: the "run now" baseline. */
function runNowAvg(view: GridView, hours: number): number | null {
  const vals = view.slots.slice(0, Math.ceil(hours * 2)).map(slotValue);
  if (!vals.length || vals.some((v) => v == null)) return null;
  return (vals as number[]).reduce((a, b) => a + b, 0) / vals.length;
}

export function GridPageBody() {
  const params = useSearchParams();
  const router = useRouter();
  const pathname = usePathname();
  const region = parseRegion(params.get("region"));
  const postcode = parsePostcode(params.get("postcode"));
  const query = postcode ? `postcode=${postcode}` : region ? `region=${region}` : "";

  const state = useGridSnapshot(query);
  const view = state.status === "ready" ? state.view : null;
  const regionId = view ? ((view.snapshot as RegionalSnapshot).region_id ?? null) : region;
  const heatmap = useJson<HeatmapResponse>(view ? `/api/heatmap${regionId ? `?region=${regionId}` : ""}` : null);
  const prices = useJson<PricesResponse>(regionId ? `/api/prices?region=${regionId}` : null);

  const clean = useMemo(() => {
    if (!view) return null;
    const w = cleanestWindow(view, 4);
    return w ? { start: w.start, end: w.end, label: `Cleanest 4h · ${Math.round(w.avg)} g` } : null;
  }, [view]);
  const domain = useMemo(() => (view ? domainOf(view.slots, view.now) : null), [view]);
  const band = view?.snapshot.band ?? null;
  const priceBySlot = useMemo(() => {
    const m = new Map<string, number>();
    if (prices.status === "ready") for (const p of prices.data.slots) m.set(p.from, p.price);
    return m;
  }, [prices]);

  const choose = (next: { region: number | null; postcode: string | null }) => {
    const q = new URLSearchParams();
    if (next.postcode) q.set("postcode", next.postcode);
    else if (next.region) q.set("region", String(next.region));
    router.replace(q.size ? `${pathname}?${q}` : pathname, { scroll: false });
  };

  return (
    <div className="space-y-6">
      <RegionPicker key={query} region={region} postcode={postcode} onChange={choose} />

      {state.status === "error" && <Notice>Grid data unavailable: {state.error}.</Notice>}

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[minmax(0,1fr)_360px]">
        <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div>
              <div className="text-[15px] text-ink-2">Grid now · {view?.snapshot.region ?? "…"}</div>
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
                highlight={clean}
                band={band}
                height={320}
                ariaLabel={`Average carbon intensity forecast for the next 48 hours, ${view.snapshot.region}${band ? ", with an estimated uncertainty band" : ""}, cleanest 4-hour window in the next 24 hours shaded`}
              />
            ) : (
              <Loading height={320} />
            )}
          </div>
          {view && view.slots.length > 0 && (
            <div className="mt-3 space-y-2">
              <ChartLegend band={!!band} clean="Cleanest 4h, next 24h" />
              <p className="text-sm text-ink-2">
                {band ? (
                  <>
                    <DataLabel kind="estimated">band</DataLabel> {band.label.replace(/^estimated · /, "")}
                  </>
                ) : (
                  "No uncertainty band: not enough forecast-vs-actual history logged yet."
                )}
              </p>
            </div>
          )}

          <div className="mt-7 border-t border-line pt-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-lg font-semibold text-ink">Electricity price</h2>
              {prices.status === "ready" && (
                <DataLabel kind={prices.data.source === "live" ? "live" : "cached"}>
                  published to {fmtDayTime(prices.data.published_until ?? "")}
                </DataLabel>
              )}
            </div>
            {!regionId ? (
              <p className="mt-3 text-[15px] text-ink-2">
                Prices are regional: pick a region or postcode to see Octopus Agile half-hourly prices on the same time axis.
              </p>
            ) : prices.status === "ready" && domain ? (
              <>
                <PriceChart
                  slots={prices.data.slots}
                  domain={domain}
                  ariaLabel={`Octopus Agile half-hourly price, ${prices.data.region}, on the same time axis as the forecast`}
                />
                <p className="mt-2 text-sm text-ink-2">{prices.data.label}</p>
              </>
            ) : prices.status === "error" ? (
              <Notice tone="muted">Prices unavailable right now ({prices.error}).</Notice>
            ) : (
              <Loading height={150} />
            )}
          </div>
        </Card>

        <BestTimesCard view={view} />
      </div>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-[360px_minmax(0,1fr)]">
        <MixCard view={view} />
        <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-lg font-semibold text-ink">Clean hours</h2>
            {heatmap.status === "ready" && (
              <DataLabel kind={heatmap.data.basis === "actual" ? "actual" : "forecast"}>
                {heatmap.data.slots} half-hours
              </DataLabel>
            )}
          </div>
          <p className="mt-1 text-sm text-ink-2">
            Median intensity by day and hour (UK time) over the last {heatmap.status === "ready" ? heatmap.data.weeks : 8} weeks
            {heatmap.status === "ready" &&
              (heatmap.data.basis === "actual"
                ? " · NESO actuals"
                : " · NESO forecasts (no regional actuals are published)")}
            {heatmap.status === "ready" && heatmap.data.from && heatmap.data.to
              ? ` · ${fmtDateTime(heatmap.data.from)} – ${fmtDateTime(heatmap.data.to)}`
              : ""}
          </p>
          <div className="mt-4">
            {heatmap.status === "ready" ? (
              <>
                <CleanHoursHeatmap data={heatmap.data} />
                <details className="mt-3">
                  <summary className="cursor-pointer text-[15px] font-medium text-brand">Show as a table</summary>
                  <div className="mt-3">
                    <HeatmapTable data={heatmap.data} />
                  </div>
                </details>
              </>
            ) : heatmap.status === "error" ? (
              <Notice tone="muted">History unavailable ({heatmap.error}).</Notice>
            ) : (
              <Loading height={300} />
            )}
          </div>
        </Card>
      </div>

      <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
        <h2 className="text-lg font-semibold text-ink">Half-hourly data</h2>
        <p className="mt-1 text-sm text-ink-2">The forecast and prices behind the charts, as a table.</p>
        {view && (
          <details className="mt-4">
            <summary className="cursor-pointer text-[15px] font-medium text-brand">Show {view.slots.length} slots</summary>
            <div className="mt-3 max-h-96 overflow-auto rounded-lg border border-line">
              <table className="w-full min-w-[520px] text-sm">
                <thead className="sticky top-0 bg-page text-left text-ink-2">
                  <tr>
                    <th className="px-3 py-2 font-medium">Slot (UK time)</th>
                    <th className="px-3 py-2 text-right font-medium">gCO₂/kWh</th>
                    {band && <th className="px-3 py-2 text-right font-medium">Band (est.)</th>}
                    <th className="px-3 py-2 font-medium">Type</th>
                    {regionId && <th className="px-3 py-2 text-right font-medium">p/kWh</th>}
                  </tr>
                </thead>
                <tbody className="divide-y divide-line">
                  {view.slots.map((s) => {
                    const v = slotValue(s);
                    const price = priceBySlot.get(s.from);
                    return (
                      <tr key={s.from}>
                        <td className="num px-3 py-1.5">
                          {fmtDayTime(s.from)}–{fmtTime(s.to)}
                        </td>
                        <td className="num px-3 py-1.5 text-right">{fmtG(v)}</td>
                        {band && (
                          <td className="num px-3 py-1.5 text-right text-ink-2">
                            {v == null ? "–" : `${Math.round(Math.max(0, v * (1 + band.low)))}–${Math.round(v * (1 + band.high))}`}
                          </td>
                        )}
                        <td className="px-3 py-1.5 text-ink-2">{s.actual != null ? "actual" : "forecast"}</td>
                        {regionId && (
                          <td className="num px-3 py-1.5 text-right">
                            {price == null ? <span className="text-ink-2">not published</span> : price.toFixed(2)}
                          </td>
                        )}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </details>
        )}
      </Card>
    </div>
  );
}

function BestTimesCard({ view }: { view: GridView | null }) {
  const [hours, setHours] = useState<number>(4);
  const blocks = view ? bestTimes(view.slots, hours, view.now) : [];
  const base = view ? runNowAvg(view, hours) : null;

  return (
    <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
      <h2 className="text-lg font-semibold text-ink">Best times, next 48h</h2>
      <p className="mt-1 flex flex-wrap items-center gap-2 text-sm text-ink-2">
        Cleanest blocks, ranked <DataLabel kind="forecast" />
      </p>
      <div role="tablist" aria-label="Block length" className="mt-4 grid grid-cols-4 rounded-lg border border-line p-1">
        {CLEAN_BLOCK_HOURS.map((h) => (
          <button
            key={h}
            role="tab"
            aria-selected={hours === h}
            onClick={() => setHours(h)}
            className={cn(
              "num h-10 rounded-md text-[15px]",
              hours === h ? "bg-brand text-white" : "text-ink hover:bg-page",
            )}
          >
            {h}h
          </button>
        ))}
      </div>
      <ol className="mt-4 divide-y divide-line">
        {view && blocks.length === 0 && <li className="py-3.5 text-[15px] text-ink-2">The forecast is shorter than {hours}h.</li>}
        {blocks.map((b) => {
          const pct = base ? ((base - b.avg) / base) * 100 : null;
          return (
            <li key={b.start} className="flex items-center justify-between gap-3 py-3.5">
              <div className="flex items-center gap-3">
                <span className="num grid size-8 place-items-center rounded-full bg-page text-sm text-ink-2">{b.rank}</span>
                <div>
                  <div className="num text-[15px] text-ink">
                    {fmtDayTime(b.start)}–{fmtTime(b.end)}
                  </div>
                  <div className="num text-sm text-ink-2">{b.start <= (view?.now ?? 0) ? "starts now" : `${hours}h block`}</div>
                </div>
              </div>
              <div className="text-right">
                <div className="num text-[15px] font-semibold text-ink">{Math.round(b.avg)} g</div>
                <div className="num text-sm text-brand" title="Against starting now">
                  {pct != null && pct >= 0.5 ? `−${Math.round(pct)}% vs now` : pct != null ? "same as now" : ""}
                </div>
              </div>
            </li>
          );
        })}
        {!view && <li className="py-3.5 text-[15px] text-ink-2">Loading…</li>}
      </ol>
    </Card>
  );
}

function MixCard({ view }: { view: GridView | null }) {
  const mix = view?.snapshot.generation_mix;
  return (
    <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-7">
      <h2 className="text-lg font-semibold text-ink">Generation mix</h2>
      <p className="mt-1 flex flex-wrap items-center gap-2 text-sm text-ink-2">
        <span>{view?.snapshot.region ?? "…"} · NESO · share of generation</span>
        {mix && view && <DataLabel kind={view.stale ? "cached" : "live"}>at {fmtDateTime(view.fetchedAt)}</DataLabel>}
      </p>
      {mix ? (
        <ul className="mt-5 space-y-2.5">
          {Object.entries(mix)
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
  );
}

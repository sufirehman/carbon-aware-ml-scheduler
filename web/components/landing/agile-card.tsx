"use client";

import { useMemo, useState } from "react";
import Link from "next/link";
import { Card } from "@/components/ui/card";
import { DataLabel } from "@/components/data-label";
import { PriceChart } from "@/components/charts/price-chart";
import type { PricesResponse } from "@/lib/api";
import { agileCost } from "@/lib/calculator";
import { DEFAULT_FORM } from "@/lib/calculator-form";
import { REGIONS } from "@/lib/regions";
import { useJson } from "@/lib/use-json";
import { fmtDayTime, fmtTime } from "@/lib/format";

/** The window the card looks for: the calculator's default job length. */
const HOURS = DEFAULT_FORM.hours;

/**
 * Hero card: today's live Octopus Agile prices for a region, with the price now and the cheapest
 * HOURS-long window still published. Every figure is live; if Octopus is down it says so.
 */
export function AgileCard() {
  const [region, setRegion] = useState(DEFAULT_FORM.region);
  const prices = useJson<PricesResponse>(`/api/prices?region=${region}`);
  const data = prices.status === "ready" ? prices.data : null;

  const view = useMemo(() => {
    if (!data || data.slots.length === 0) return null;
    const now = Date.now();
    const until = Date.parse(data.slots[data.slots.length - 1].to);
    // A flat 1 kW load: avgPrice is then the window's average p/kWh, whatever the GPU.
    const r = agileCost(data.slots, { gpuWatts: 1000, count: 1, hostWatts: 0, hours: HOURS }, now, (until - now) / 3_600_000);
    const current = data.slots.find((s) => Date.parse(s.from) <= now && now < Date.parse(s.to)) ?? null;
    return { now, until, cheapest: r.cheapest, current };
  }, [data]);

  return (
    <Card className="gap-0 rounded-2xl p-6 shadow-[0_12px_32px_-12px_rgba(11,18,32,0.12)] ring-line">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <label className="flex items-center gap-2 text-[15px] font-semibold text-ink">
          <span>Octopus Agile ·</span>
          <select
            className="h-10 rounded-lg border border-line bg-surface px-2.5 text-[15px] font-normal text-ink"
            value={region}
            onChange={(e) => setRegion(Number(e.target.value))}
            aria-label="Region"
          >
            {Object.entries(REGIONS).map(([id, name]) => (
              <option key={id} value={id}>
                {name}
              </option>
            ))}
          </select>
        </label>
        {data && <DataLabel kind={data.source}>{(data.detail ?? "").replace(/^(live|cached) · /, "")}</DataLabel>}
      </div>

      {prices.status === "error" ? (
        <p className="mt-5 rounded-xl border border-warn-line bg-warn-bg p-4 text-[15px] text-warn">
          Live Agile prices are unavailable right now ({prices.error}). Nothing is shown rather than old prices.
        </p>
      ) : !view ? (
        <div className="mt-5 h-[300px] animate-pulse rounded-xl bg-page" aria-label="Loading prices" />
      ) : (
        <>
          <div className="mt-5 flex flex-wrap items-end justify-between gap-4">
            <div>
              <div className="text-sm text-ink-2">Now</div>
              <div className="flex items-baseline gap-2">
                <span className="num text-5xl font-semibold text-ink">{view.current ? view.current.price.toFixed(1) : "–"}</span>
                <span className="num text-sm text-ink-2">p/kWh</span>
              </div>
            </div>
            {view.cheapest && (
              <div className="rounded-lg border border-brand-line bg-brand-tint px-4 py-2.5">
                <div className="text-[13px] text-brand">Cheapest {HOURS}h still published</div>
                <div className="num text-[15px] font-medium text-ink">
                  {fmtDayTime(view.cheapest.start)}–{fmtTime(view.cheapest.end)} · {view.cheapest.avgPrice.toFixed(1)} p/kWh
                </div>
              </div>
            )}
          </div>
          <div className="mt-4">
            <PriceChart
              slots={data!.slots}
              domain={{ min: view.now, max: view.until }}
              height={210}
              ariaLabel={`Octopus Agile half-hourly prices for ${REGIONS[region]} until ${fmtDayTime(view.until)}`}
            />
          </div>
          <div className="mt-3 flex flex-wrap items-center justify-between gap-3 text-sm text-ink-2">
            <span>Unit rate inc. VAT, excludes the standing charge. Published until {fmtDayTime(view.until)}.</span>
            <Link href={`/calculator?region=${region}`} className="text-[15px] font-semibold text-brand hover:underline">
              Price your own job →
            </Link>
          </div>
        </>
      )}
    </Card>
  );
}

"use client";

import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { HeatmapChart } from "echarts/charts";
import { GridComponent, TooltipComponent, VisualMapComponent } from "echarts/components";
import { SVGRenderer } from "echarts/renderers";
import type { HeatmapResponse } from "@/lib/api";
import { CHART, chartFonts } from "./intensity-chart";

echarts.use([HeatmapChart, GridComponent, TooltipComponent, VisualMapComponent, SVGRenderer]);

// Sequential, one hue (magnitude): light = cleaner, dark = dirtier. Never a rainbow.
export const HEAT_RAMP = ["#eff6ff", "#bfdbfe", "#60a5fa", "#2563eb", "#1e3a8a"];
const HOURS = Array.from({ length: 24 }, (_, h) => `${String(h).padStart(2, "0")}:00`);

/** Day of week x hour of day, median gCO2/kWh. */
export function CleanHoursHeatmap({ data, height = 300 }: { data: HeatmapResponse; height?: number }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: "svg" });
    const { mono, sans } = chartFonts();
    const points: [number, number, number, number][] = [];
    let lo = Infinity;
    let hi = -Infinity;
    data.cells.forEach((row, d) =>
      row.forEach((v, h) => {
        if (v == null) return;
        points.push([h, d, v, data.counts[d][h]]);
        lo = Math.min(lo, v);
        hi = Math.max(hi, v);
      }),
    );

    chart.setOption({
      animation: false,
      textStyle: { fontFamily: sans, color: CHART.ink2 },
      grid: { left: 44, right: 12, top: 8, bottom: 64 },
      tooltip: {
        borderColor: CHART.line,
        textStyle: { color: CHART.ink, fontFamily: sans, fontSize: 13 },
        formatter: (p: { data: [number, number, number, number] }) => {
          const [h, d, v, n] = p.data;
          return `<div style="font-family:${mono}">${data.days[d]} ${HOURS[h]}–${String(h + 1).padStart(2, "0")}:00</div>
            <div>median <b style="font-family:${mono}">${Math.round(v)}</b> gCO₂/kWh</div>
            <div style="color:${CHART.ink2}">${n} half-hours · ${data.basis ?? ""}</div>`;
        },
      },
      xAxis: {
        type: "category",
        data: HOURS,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: CHART.ink2, fontFamily: mono, fontSize: 12, interval: 2, formatter: (v: string) => v.slice(0, 2) },
      },
      yAxis: {
        type: "category",
        data: data.days,
        inverse: true,
        axisLine: { show: false },
        axisTick: { show: false },
        axisLabel: { color: CHART.ink2, fontFamily: mono, fontSize: 12 },
      },
      visualMap: {
        min: Number.isFinite(lo) ? Math.floor(lo) : 0,
        max: Number.isFinite(hi) ? Math.ceil(hi) : 1,
        dimension: 2,
        orient: "horizontal",
        left: "center",
        bottom: 0,
        itemWidth: 12,
        itemHeight: 200,
        calculable: false,
        text: ["dirtier", "cleaner"],
        textStyle: { color: CHART.ink2, fontFamily: sans, fontSize: 12 },
        inRange: { color: HEAT_RAMP },
        formatter: (v: number) => `${Math.round(v)} g`,
      },
      series: [
        {
          type: "heatmap",
          data: points,
          itemStyle: { borderColor: "#ffffff", borderWidth: 2, borderRadius: 3 },
          emphasis: { itemStyle: { borderColor: CHART.ink, borderWidth: 1 } },
        },
      ],
    });
    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.dispose();
    };
  }, [data]);

  return (
    <div className="overflow-x-auto">
      <div
        ref={ref}
        role="img"
        aria-label={`Median carbon intensity by day of week and hour of day, ${data.region}, last ${data.weeks} weeks`}
        style={{ height, minWidth: 560 }}
        className="w-full"
      />
    </div>
  );
}

/** The heatmap as a table (accessible, and readable without colour). */
export function HeatmapTable({ data }: { data: HeatmapResponse }) {
  return (
    <div className="max-h-80 overflow-auto rounded-lg border border-line">
      <table className="w-full text-sm">
        <thead className="sticky top-0 bg-page text-ink-2">
          <tr>
            <th className="px-2 py-1.5 text-left font-medium">Hour</th>
            {data.days.map((d) => (
              <th key={d} className="px-2 py-1.5 text-right font-medium">
                {d}
              </th>
            ))}
          </tr>
        </thead>
        <tbody className="divide-y divide-line">
          {HOURS.map((h, hi) => (
            <tr key={h}>
              <td className="num px-2 py-1">{h}</td>
              {data.days.map((d, di) => (
                <td key={d} className="num px-2 py-1 text-right">
                  {data.cells[di][hi] == null ? "–" : Math.round(data.cells[di][hi]!)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

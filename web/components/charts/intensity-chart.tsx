"use client";

import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import { GridComponent, MarkAreaComponent, MarkLineComponent, TooltipComponent } from "echarts/components";
import { SVGRenderer } from "echarts/renderers";
import type { Slot } from "@/lib/api";
import { slotValue } from "@/lib/grid-math";
import { fmtDayTime, fmtTime } from "@/lib/format";

echarts.use([LineChart, GridComponent, TooltipComponent, MarkAreaComponent, MarkLineComponent, SVGRenderer]);

// Design tokens (validated pair: forecast blue + brand green, see dataviz check in docs).
const FORECAST = "#1d4ed8";
const BRAND = "#15803d";
const BRAND_TINT = "rgba(21, 128, 61, 0.12)";
const INK = "#0b1220";
const INK_2 = "#4b5563";
const LINE = "#e6e8ec";

export interface Highlight {
  start: number;
  end: number;
  label: string;
}

export function IntensityChart({
  slots,
  now,
  highlight,
  height = 280,
  compact = false,
  ariaLabel,
}: {
  slots: Slot[];
  now: number;
  highlight?: Highlight | null;
  height?: number;
  /** Strip mode: no y-axis, relative x labels (Now, +12h ...). */
  compact?: boolean;
  ariaLabel: string;
}) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: "svg" });
    const css = getComputedStyle(document.documentElement);
    const mono = `${css.getPropertyValue("--font-plex-mono").trim() || "ui-monospace"}, monospace`;
    const sans = `${css.getPropertyValue("--font-plex-sans").trim() || "system-ui"}, sans-serif`;

    // Plot each slot at its midpoint; the first point is clamped to "now".
    const data = slots.map((s, i) => {
      const t = i === 0 ? Math.max(now, Date.parse(s.from)) : (Date.parse(s.from) + Date.parse(s.to)) / 2;
      return { value: [t, slotValue(s)], kind: s.actual != null ? "actual" : "forecast", slot: s };
    });
    const xMin = data.length ? (data[0].value[0] as number) : now;
    const xMax = slots.length ? Date.parse(slots[slots.length - 1].to) : now;
    // Strip mode plots hours from now on a value axis, so ticks land on Now, +12h, +24h ...
    const X = (t: number) => (compact ? (t - now) / 3600_000 : t);
    for (const d of data) d.value[0] = X(d.value[0] as number);

    chart.setOption({
      animation: false,
      textStyle: { fontFamily: sans, color: INK_2 },
      grid: compact ? { left: 4, right: 16, top: 8, bottom: 28 } : { left: 48, right: 16, top: 40, bottom: 32 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "line", lineStyle: { color: INK_2, width: 1 } },
        borderColor: LINE,
        textStyle: { color: INK, fontFamily: sans, fontSize: 13 },
        formatter: (params: { data: { slot: Slot; kind: string } }[]) => {
          const p = params[0]?.data;
          if (!p) return "";
          const v = slotValue(p.slot);
          return `<div style="font-family:${mono}">${fmtDayTime(p.slot.from)}–${fmtTime(p.slot.to)}</div>
            <div><b style="font-family:${mono}">${v == null ? "–" : Math.round(v)}</b> gCO₂/kWh · ${p.kind}</div>`;
        },
      },
      xAxis: {
        type: compact ? "value" : "time",
        min: X(xMin),
        max: compact ? Math.max(48, X(xMax)) : xMax,
        axisLine: { lineStyle: { color: LINE } },
        axisTick: { show: false },
        splitLine: { show: false },
        axisLabel: {
          color: INK_2,
          fontFamily: mono,
          fontSize: 12,
          hideOverlap: true,
          formatter: compact ? (h: number) => (h <= 0 ? "Now" : `+${Math.round(h)}h`) : (v: number) => fmtTime(v),
        },
        ...(compact ? { interval: 12 } : { minInterval: 3 * 3600_000 }),
      },
      yAxis: {
        type: "value",
        show: !compact,
        min: 0,
        name: compact ? undefined : "gCO₂/kWh",
        nameGap: 16,
        nameTextStyle: { color: INK_2, fontFamily: mono, fontSize: 12, align: "right" },
        axisLabel: { color: INK_2, fontFamily: mono, fontSize: 12 },
        splitLine: { lineStyle: { color: LINE } },
      },
      series: [
        {
          type: "line",
          name: "Average intensity",
          data,
          showSymbol: false,
          symbolSize: 8,
          smooth: 0.25,
          lineStyle: { color: FORECAST, width: 2 },
          itemStyle: { color: FORECAST },
          areaStyle: { color: "rgba(29, 78, 216, 0.06)" },
          markArea: highlight
            ? {
                silent: true,
                itemStyle: { color: BRAND_TINT },
                label: {
                  show: !compact,
                  position: "insideTopLeft",
                  offset: [6, 4],
                  color: BRAND,
                  fontFamily: sans,
                  fontSize: 12,
                  fontWeight: 600,
                  formatter: highlight.label,
                },
                data: [[{ xAxis: X(highlight.start) }, { xAxis: X(highlight.end) }]],
              }
            : undefined,
          markLine: {
            silent: true,
            symbol: "none",
            lineStyle: { color: INK, type: "dashed", width: 1 },
            label: { show: false },
            data: [{ xAxis: X(Math.max(now, xMin)) }],
          },
        },
      ],
    });

    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.dispose();
    };
  }, [slots, now, highlight, compact]);

  return <div ref={ref} role="img" aria-label={ariaLabel} style={{ height }} className="w-full" />;
}

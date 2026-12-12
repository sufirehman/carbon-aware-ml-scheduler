"use client";

import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import { GridComponent, MarkAreaComponent, MarkLineComponent, TooltipComponent } from "echarts/components";
import { SVGRenderer } from "echarts/renderers";
import type { Slot } from "@/lib/api";
import { bandOf, slotValue } from "@/lib/grid-math";
import { fmtDayTime, fmtTime } from "@/lib/format";

echarts.use([LineChart, GridComponent, TooltipComponent, MarkAreaComponent, MarkLineComponent, SVGRenderer]);

// Design tokens (validated pair: forecast blue + brand green, see dataviz check in docs).
export const CHART = {
  forecast: "#1d4ed8",
  bandFill: "rgba(29, 78, 216, 0.14)",
  brand: "#15803d",
  brandTint: "rgba(21, 128, 61, 0.14)",
  danger: "#b91c1c",
  ink: "#0b1220",
  ink2: "#4b5563",
  line: "#e6e8ec",
};

export function chartFonts() {
  const css = getComputedStyle(document.documentElement);
  return {
    mono: `${css.getPropertyValue("--font-plex-mono").trim() || "ui-monospace"}, monospace`,
    sans: `${css.getPropertyValue("--font-plex-sans").trim() || "system-ui"}, sans-serif`,
  };
}

export interface Highlight {
  start: number;
  end: number;
  label: string;
}

export interface TimeDomain {
  min: number;
  max: number;
}

/** The x range an intensity chart uses for these slots (so a price panel can share it). */
export function domainOf(slots: Slot[], now: number): TimeDomain {
  return {
    min: slots.length ? Math.max(now, Date.parse(slots[0].from)) : now,
    max: slots.length ? Date.parse(slots[slots.length - 1].to) : now,
  };
}

export function IntensityChart({
  slots,
  now,
  highlight,
  highlights,
  band,
  deadline,
  height = 280,
  compact = false,
  ariaLabel,
}: {
  slots: Slot[];
  now: number;
  highlight?: Highlight | null;
  /** Several shaded spans (e.g. a split plan's run segments). */
  highlights?: Highlight[];
  /** Relative error band: value x (1 + low) .. value x (1 + high). */
  band?: { low: number; high: number } | null;
  deadline?: number | null;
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
    const { mono, sans } = chartFonts();
    const { min: xMin, max: xMax } = domainOf(slots, now);

    // Plot each slot at its midpoint; the first point is clamped to "now".
    const X = (t: number) => (compact ? (t - now) / 3600_000 : t);
    const points = slots.map((s, i) => {
      const t = i === 0 ? xMin : (Date.parse(s.from) + Date.parse(s.to)) / 2;
      return { t: X(t), v: slotValue(s), s };
    });
    const data = points.map((p) => ({ value: [p.t, p.v], kind: p.s.actual != null ? "actual" : "forecast", slot: p.s }));
    const bands = band ? points.map((p) => (p.v == null ? null : bandOf(p.v, band))) : null;

    const spans = [...(highlights ?? []), ...(highlight ? [highlight] : [])];
    const marks: object[] = [{ xAxis: X(Math.max(now, xMin)), lineStyle: { color: CHART.ink, type: "dashed", width: 1 } }];
    if (deadline != null && deadline <= xMax) {
      marks.push({
        xAxis: X(deadline),
        lineStyle: { color: CHART.danger, type: "dashed", width: 2 },
        label: { show: !compact, formatter: "deadline", position: "end", distance: 4, align: "right", color: CHART.danger, fontFamily: mono, fontSize: 12 },
      });
    }

    const bandSeries = bands
      ? [
          {
            type: "line",
            name: "band-low",
            stack: "band",
            data: points.map((p, i) => [p.t, bands[i]?.[0] ?? null]),
            showSymbol: false,
            smooth: 0.25,
            lineStyle: { opacity: 0 },
            silent: true,
            tooltip: { show: false },
          },
          {
            type: "line",
            name: "band",
            stack: "band",
            data: points.map((p, i) => [p.t, bands[i] ? bands[i]![1] - bands[i]![0] : null]),
            showSymbol: false,
            smooth: 0.25,
            lineStyle: { opacity: 0 },
            areaStyle: { color: CHART.bandFill },
            silent: true,
            tooltip: { show: false },
          },
        ]
      : [];

    chart.setOption({
      animation: false,
      textStyle: { fontFamily: sans, color: CHART.ink2 },
      grid: compact ? { left: 4, right: 16, top: 8, bottom: 28 } : { left: 48, right: 16, top: 40, bottom: 32 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "line", lineStyle: { color: CHART.ink2, width: 1 } },
        borderColor: CHART.line,
        textStyle: { color: CHART.ink, fontFamily: sans, fontSize: 13 },
        formatter: (params: { seriesName: string; data: { slot: Slot; kind: string } }[]) => {
          const p = params.find((x) => x.seriesName === "Average intensity")?.data;
          if (!p) return "";
          const v = slotValue(p.slot);
          const b = band && v != null ? bandOf(v, band) : null;
          return `<div style="font-family:${mono}">${fmtDayTime(p.slot.from)}–${fmtTime(p.slot.to)}</div>
            <div><b style="font-family:${mono}">${v == null ? "–" : Math.round(v)}</b> gCO₂/kWh · ${p.kind}</div>
            ${b ? `<div style="color:${CHART.ink2}">band <span style="font-family:${mono}">${Math.round(b[0])}–${Math.round(b[1])}</span> · estimated</div>` : ""}`;
        },
      },
      xAxis: {
        type: compact ? "value" : "time",
        min: X(xMin),
        max: compact ? Math.max(48, X(xMax)) : xMax,
        axisLine: { lineStyle: { color: CHART.line } },
        axisTick: { show: false },
        splitLine: { show: false },
        axisLabel: {
          color: CHART.ink2,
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
        nameTextStyle: { color: CHART.ink2, fontFamily: mono, fontSize: 12, align: "right" },
        axisLabel: { color: CHART.ink2, fontFamily: mono, fontSize: 12 },
        splitLine: { lineStyle: { color: CHART.line } },
      },
      series: [
        ...bandSeries,
        {
          type: "line",
          name: "Average intensity",
          data,
          showSymbol: false,
          symbolSize: 8,
          smooth: 0.25,
          lineStyle: { color: CHART.forecast, width: 2 },
          itemStyle: { color: CHART.forecast },
          markArea: spans.length
            ? {
                silent: true,
                itemStyle: { color: CHART.brandTint },
                label: {
                  show: !compact,
                  position: "insideTopLeft",
                  offset: [6, 4],
                  color: CHART.brand,
                  fontFamily: sans,
                  fontSize: 12,
                  fontWeight: 600,
                },
                data: spans.map((h) => [{ xAxis: X(h.start), name: h.label }, { xAxis: X(h.end) }]),
              }
            : undefined,
          markLine: { silent: true, symbol: "none", label: { show: false }, data: marks },
        },
      ],
    });

    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.dispose();
    };
  }, [slots, now, highlight, highlights, band, deadline, compact]);

  return <div ref={ref} role="img" aria-label={ariaLabel} style={{ height }} className="w-full" />;
}

/** Legend for the intensity chart: identity never by colour alone. */
export function ChartLegend({ band, clean, plan, deadline }: { band?: boolean; clean?: string; plan?: boolean; deadline?: boolean }) {
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm text-ink-2">
      <span className="inline-flex items-center gap-2">
        <span className="h-0.5 w-5 rounded bg-forecast" aria-hidden /> Forecast
      </span>
      {band && (
        <span className="inline-flex items-center gap-2">
          <span className="h-3 w-5 rounded-sm bg-forecast/15" aria-hidden /> Uncertainty band (estimated)
        </span>
      )}
      {clean && (
        <span className="inline-flex items-center gap-2">
          <span className="h-3 w-5 rounded-sm bg-brand/15" aria-hidden /> {clean}
        </span>
      )}
      {plan && (
        <span className="inline-flex items-center gap-2">
          <span className="h-3 w-5 rounded-sm bg-brand/15" aria-hidden /> Run segments
        </span>
      )}
      {deadline && (
        <span className="inline-flex items-center gap-2">
          <span className="h-0 w-5 border-t-2 border-dashed border-danger" aria-hidden /> Deadline
        </span>
      )}
      <span className="inline-flex items-center gap-2">
        <span className="h-3 w-0 border-l border-dashed border-ink" aria-hidden /> Now
      </span>
    </div>
  );
}

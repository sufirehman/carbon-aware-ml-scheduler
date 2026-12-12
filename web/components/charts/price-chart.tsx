"use client";

import { useEffect, useRef } from "react";
import * as echarts from "echarts/core";
import { LineChart } from "echarts/charts";
import { GridComponent, MarkAreaComponent, TooltipComponent } from "echarts/components";
import { SVGRenderer } from "echarts/renderers";
import type { PriceSlot } from "@/lib/api";
import { fmtDayTime, fmtTime } from "@/lib/format";
import { CHART, chartFonts, type TimeDomain } from "./intensity-chart";

echarts.use([LineChart, GridComponent, TooltipComponent, MarkAreaComponent, SVGRenderer]);

/**
 * Half-hourly prices as a step line on the same time axis as the intensity chart above it
 * (a second chart, not a second y-axis). After the last published slot the panel says so.
 */
export function PriceChart({ slots, domain, height = 150, ariaLabel }: { slots: PriceSlot[]; domain: TimeDomain; height?: number; ariaLabel: string }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const chart = echarts.init(el, undefined, { renderer: "svg" });
    const { mono, sans } = chartFonts();
    const visible = slots.filter((s) => Date.parse(s.to) > domain.min && Date.parse(s.from) < domain.max);
    const data = visible.flatMap((s) => [
      { value: [Math.max(Date.parse(s.from), domain.min), s.price], slot: s },
      { value: [Math.min(Date.parse(s.to), domain.max), s.price], slot: s },
    ]);
    const publishedUntil = visible.length ? Date.parse(visible[visible.length - 1].to) : domain.min;

    chart.setOption({
      animation: false,
      textStyle: { fontFamily: sans, color: CHART.ink2 },
      grid: { left: 48, right: 16, top: 28, bottom: 32 },
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "line", lineStyle: { color: CHART.ink2, width: 1 } },
        borderColor: CHART.line,
        textStyle: { color: CHART.ink, fontFamily: sans, fontSize: 13 },
        formatter: (params: { data: { slot: PriceSlot } }[]) => {
          const s = params[0]?.data?.slot;
          if (!s) return "";
          return `<div style="font-family:${mono}">${fmtDayTime(s.from)}–${fmtTime(s.to)}</div>
            <div><b style="font-family:${mono}">${s.price.toFixed(2)}</b> p/kWh · live</div>`;
        },
      },
      xAxis: {
        type: "time",
        min: domain.min,
        max: domain.max,
        axisLine: { lineStyle: { color: CHART.line } },
        axisTick: { show: false },
        splitLine: { show: false },
        minInterval: 3 * 3600_000,
        axisLabel: { color: CHART.ink2, fontFamily: mono, fontSize: 12, hideOverlap: true, formatter: (v: number) => fmtTime(v) },
      },
      yAxis: {
        type: "value",
        name: "p/kWh",
        nameGap: 12,
        nameTextStyle: { color: CHART.ink2, fontFamily: mono, fontSize: 12, align: "right" },
        axisLabel: { color: CHART.ink2, fontFamily: mono, fontSize: 12 },
        splitLine: { lineStyle: { color: CHART.line } },
        splitNumber: 3,
      },
      series: [
        {
          type: "line",
          name: "Price",
          data,
          showSymbol: false,
          lineStyle: { color: CHART.ink2, width: 2 },
          itemStyle: { color: CHART.ink2 },
          markArea:
            publishedUntil < domain.max
              ? {
                  silent: true,
                  itemStyle: { color: "rgba(75, 85, 99, 0.06)" },
                  label: { show: true, position: "inside", color: CHART.ink2, fontFamily: sans, fontSize: 12 },
                  data: [[{ xAxis: publishedUntil, name: "not yet published" }, { xAxis: domain.max }]],
                }
              : undefined,
        },
      ],
    });
    const ro = new ResizeObserver(() => chart.resize());
    ro.observe(el);
    return () => {
      ro.disconnect();
      chart.dispose();
    };
  }, [slots, domain]);

  return <div ref={ref} role="img" aria-label={ariaLabel} style={{ height }} className="w-full" />;
}

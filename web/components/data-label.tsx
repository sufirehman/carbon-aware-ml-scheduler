import { cn } from "@/lib/utils";

export type DataKind = "live" | "forecast" | "actual" | "cached" | "estimated" | "measured" | "sample";

const STYLES: Record<DataKind, string> = {
  live: "border-brand-line bg-brand-tint text-brand",
  actual: "border-brand-line bg-brand-tint text-brand",
  forecast: "border-blue-200 bg-forecast-tint text-forecast",
  cached: "border-warn-line bg-warn-bg text-warn",
  estimated: "border-line bg-page text-ink-2",
  measured: "border-brand-line bg-brand-tint text-brand",
  sample: "border-warn-line bg-warn-bg text-warn",
};

const NAMES: Record<DataKind, string> = {
  live: "Live",
  actual: "Actual",
  forecast: "Forecast",
  cached: "Cached",
  estimated: "Estimated",
  measured: "Measured",
  sample: "Sample data",
};

/** Where a number comes from. Every value on screen carries one of these (or a caption). */
export function DataLabel({ kind, children, className }: { kind: DataKind; children?: React.ReactNode; className?: string }) {
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1.5 rounded-md border px-2 py-0.5 font-mono text-[13px] whitespace-nowrap",
        STYLES[kind],
        className,
      )}
    >
      {NAMES[kind]}
      {children && <span className="opacity-80">{" "}· {children}</span>}
    </span>
  );
}

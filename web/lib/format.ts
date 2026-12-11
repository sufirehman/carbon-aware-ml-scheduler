/** Formatting helpers. GB grid data is shown in UK time. */
const TZ = "Europe/London";

const timeFmt = new Intl.DateTimeFormat("en-GB", { timeZone: TZ, hour: "2-digit", minute: "2-digit" });
const dayTimeFmt = new Intl.DateTimeFormat("en-GB", {
  timeZone: TZ,
  weekday: "short",
  hour: "2-digit",
  minute: "2-digit",
});

export const fmtTime = (iso: string | number | Date) => timeFmt.format(new Date(iso));
export const fmtDayTime = (iso: string | number | Date) => dayTimeFmt.format(new Date(iso));

const dateTimeFmt = new Intl.DateTimeFormat("en-GB", {
  timeZone: TZ,
  weekday: "short",
  day: "numeric",
  month: "short",
  hour: "2-digit",
  minute: "2-digit",
});
/** e.g. "Thu 11 Dec, 12:44" (UK time). */
export const fmtDateTime = (iso: string | number | Date) => dateTimeFmt.format(new Date(iso));

export function fmtAge(ms: number): string {
  const min = Math.max(0, Math.round(ms / 60000));
  if (min < 1) return "just now";
  if (min < 60) return `${min} min ago`;
  const h = Math.floor(min / 60);
  return `${h}h ${min % 60}m ago`;
}

export function fmtDuration(ms: number): string {
  const min = Math.max(0, Math.round(ms / 60000));
  const h = Math.floor(min / 60);
  return h > 0 ? `${h}h ${String(min % 60).padStart(2, "0")}m` : `${min}m`;
}

export const fmtG = (v: number | null | undefined) => (v == null ? "–" : Math.round(v).toString());

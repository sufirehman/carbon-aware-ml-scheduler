import { Card } from "@/components/ui/card";

/** Placeholder for a page whose features land in a later roadmap phase. */
export function PhaseNote({ phase, title, items }: { phase: string; title: string; items: string[] }) {
  return (
    <Card className="gap-0 rounded-2xl p-7 ring-line">
      <div className="font-mono text-[13px] font-medium tracking-wide text-brand uppercase">{phase}</div>
      <h2 className="mt-2 text-xl font-semibold text-ink">{title}</h2>
      <ul className="mt-4 space-y-2 text-[15px] leading-relaxed text-ink-2">
        {items.map((item) => (
          <li key={item} className="flex gap-3">
            <span aria-hidden className="mt-2.5 size-1.5 shrink-0 rounded-full bg-line" />
            <span>{item}</span>
          </li>
        ))}
      </ul>
    </Card>
  );
}

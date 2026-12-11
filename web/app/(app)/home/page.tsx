import type { Metadata } from "next";
import Link from "next/link";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { PageHeader } from "@/components/page-header";
import { HomeGridCard } from "@/components/grid/grid-views";
import { PhaseNote } from "@/components/phase-note";

export const metadata: Metadata = { title: "Home" };

const KPIS = ["Energy this month", "Emissions", "Electricity cost", "Saved vs running now"];

export default function HomePage() {
  return (
    <>
      <PageHeader
        title="Overview"
        description="Your jobs, energy and carbon at a glance."
        action={
          <Button asChild className="h-12 px-6 text-base">
            <Link href="/plan">+ New job</Link>
          </Button>
        }
      />
      <div className="grid gap-5 sm:grid-cols-2 xl:grid-cols-4">
        {KPIS.map((k, i) => (
          <Card
            key={k}
            className={`gap-0 rounded-2xl p-6 ring-line ${i === 3 ? "bg-brand-tint ring-brand-line" : ""}`}
          >
            <div className={`text-[15px] ${i === 3 ? "text-brand" : "text-ink-2"}`}>{k}</div>
            <div className="num mt-3 text-4xl font-semibold text-ink-2">–</div>
            <div className="mt-2 text-sm text-ink-2">No jobs in the ledger yet</div>
          </Card>
        ))}
      </div>
      <div className="mt-6 grid gap-6 xl:grid-cols-[minmax(0,1fr)_420px]">
        <HomeGridCard />
        <PhaseNote
          phase="Phase 2 · Run"
          title="This week"
          items={[
            "Weekly insights from your own runs: your cleanest slots, idle GPUs, jobs that could pause.",
            "Active jobs with live state: Waiting, Running, Paused, Done.",
          ]}
        />
      </div>
    </>
  );
}

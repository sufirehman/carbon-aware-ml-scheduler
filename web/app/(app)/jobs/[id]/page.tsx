import { Suspense } from "react";
import type { Metadata } from "next";
import Link from "next/link";
import { PageHeader } from "@/components/page-header";
import { PhaseNote } from "@/components/phase-note";

export const metadata: Metadata = { title: "Job" };

async function JobTitle({ params }: { params: Promise<{ id: string }> }) {
  const { id } = await params;
  return <span className="font-mono">{id}</span>;
}

export default function JobDetailPage({ params }: PageProps<"/jobs/[id]">) {
  return (
    <>
      <PageHeader
        eyebrow={
          <Link href="/jobs" className="hover:underline">
            Jobs
          </Link>
        }
        title={
          <Suspense fallback={<span className="font-mono">…</span>}>
            <JobTitle params={params} />
          </Suspense>
        }
      />
      <PhaseNote
        phase="Phase 2 · Run"
        title="Job detail"
        items={[
          "Intensity during the job with pause and resume markers; power trace.",
          "Event log: planned, started, paused, resumed, re-planned.",
          "Totals so far (energy, emissions, run average) and savings against running now. Download report.",
        ]}
      />
    </>
  );
}

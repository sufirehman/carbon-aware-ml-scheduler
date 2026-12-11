import type { Metadata } from "next";
import { PageHeader } from "@/components/page-header";
import { PhaseNote } from "@/components/phase-note";

export const metadata: Metadata = { title: "Jobs" };

export default function JobsPage() {
  return (
    <>
      <PageHeader title="Jobs" description="Every planned and running job, with its state and next action." />
      <PhaseNote
        phase="Phase 2 · Run"
        title="Jobs appear here once the run agent reports them"
        items={[
          "State chips: Waiting, Running, Paused, Done.",
          "Progress, next action (resumes, ends, starts) and expected CO₂ against running now.",
        ]}
      />
    </>
  );
}

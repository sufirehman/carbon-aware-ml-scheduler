import type { Metadata } from "next";
import { PageHeader } from "@/components/page-header";
import { PhaseNote } from "@/components/phase-note";

export const metadata: Metadata = { title: "Plan a job" };

export default function PlanPage() {
  return (
    <>
      <PageHeader title="Plan a job" description="Describe it once. CAML-TC finds the cleanest way to finish before your deadline." />
      <PhaseNote
        phase="Phase 1 · See & Plan"
        title="The planner form arrives next"
        items={[
          "Job spec: GPU model and count from the hardware library, compute hours, deadline, can it pause, region.",
          "The plan drawn over the intensity curve, with run segments shaded and pauses marked.",
          "Run now vs best window vs split plan, with carbon, £, delay and whole-run confidence side by side.",
          "The API's POST /plan already returns the best single window and its saving against running now.",
        ]}
      />
    </>
  );
}

import type { Metadata } from "next";
import { PageHeader } from "@/components/page-header";
import { PhaseNote } from "@/components/phase-note";

export const metadata: Metadata = { title: "Lab" };

export default function LabPage() {
  return (
    <>
      <PageHeader title="Lab" description="Compare scheduling strategies on logged grid data." />
      <PhaseNote
        phase="Phase 4 · Evidence"
        title="Strategy backtests"
        items={[
          "Run now vs best window vs split (DP) vs RL vs power cap, on days the strategies have not seen.",
          "Built on the forecast log that the scheduled logger writes every 30 minutes.",
        ]}
      />
    </>
  );
}

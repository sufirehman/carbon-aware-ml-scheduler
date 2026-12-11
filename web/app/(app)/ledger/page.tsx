import type { Metadata } from "next";
import { PageHeader } from "@/components/page-header";
import { PhaseNote } from "@/components/phase-note";

export const metadata: Metadata = { title: "Ledger & reports" };

export default function LedgerPage() {
  return (
    <>
      <PageHeader title="Ledger & reports" description="Every run with its energy, carbon, cost and savings against running now." />
      <PhaseNote
        phase="Phases 2–3"
        title="Ledger and exports"
        items={[
          "Filterable job table and monthly totals.",
          "PDF and CSV reports with a methods appendix: data source, average vs marginal, estimated vs measured.",
          "Import a CodeCarbon emissions.csv to see what past runs would have emitted.",
        ]}
      />
    </>
  );
}

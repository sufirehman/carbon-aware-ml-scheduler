import type { Metadata } from "next";
import { PageHeader } from "@/components/page-header";
import { PhaseNote } from "@/components/phase-note";

export const metadata: Metadata = { title: "Settings" };

export default function SettingsPage() {
  return (
    <>
      <PageHeader title="Settings" description="Region, hardware, alerts and defaults." />
      <PhaseNote
        phase="Phases 1–3"
        title="Settings"
        items={[
          "Region: GB national, one of 14 DNO regions, or a postcode.",
          "Hardware library with vendor power ratings, editable per user.",
          "Alert channels (email, Slack), integrations and objective defaults.",
        ]}
      />
    </>
  );
}

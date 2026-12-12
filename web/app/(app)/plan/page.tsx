import type { Metadata } from "next";
import { Suspense } from "react";
import { PageHeader } from "@/components/page-header";
import { PlanPageBody } from "@/components/plan/plan-page";

export const metadata: Metadata = { title: "Plan a job" };

export default function PlanPage() {
  return (
    <>
      <PageHeader title="Plan a job" description="Describe it once. CAML-TC finds the cleanest way to finish before your deadline." />
      {/* The job lives in the URL (shareable), so the body renders on the client. */}
      <Suspense fallback={<div className="h-[720px] animate-pulse rounded-2xl bg-page" aria-label="Loading planner" />}>
        <PlanPageBody />
      </Suspense>
    </>
  );
}

import type { Metadata } from "next";
import { Suspense } from "react";
import { Button } from "@/components/ui/button";
import { PageHeader } from "@/components/page-header";
import { GridPageBody } from "@/components/grid/grid-page";

export const metadata: Metadata = { title: "Grid" };

export default function GridPage() {
  return (
    <>
      <PageHeader
        title="Grid"
        description="Average carbon intensity (NESO) for GB, its 14 regions or your postcode: 48h forecast, mix, clean hours and prices."
        action={
          <Button disabled className="h-11 px-5 text-[15px]" title="Alerts arrive in Phase 3">
            Set alert
          </Button>
        }
      />
      {/* The region lives in the URL (useSearchParams), so the body renders on the client. */}
      <Suspense fallback={<div className="h-[640px] animate-pulse rounded-2xl bg-page" aria-label="Loading grid" />}>
        <GridPageBody />
      </Suspense>
    </>
  );
}

import type { Metadata } from "next";
import { Button } from "@/components/ui/button";
import { PageHeader } from "@/components/page-header";
import { GridPageBody } from "@/components/grid/grid-views";

export const metadata: Metadata = { title: "Grid" };

export default function GridPage() {
  return (
    <>
      <PageHeader
        title="Grid"
        description="GB national · average carbon intensity (NESO). Regions, uncertainty band, clean-hours heatmap and prices arrive next."
        action={
          <Button disabled className="h-11 px-5 text-[15px]" title="Alerts arrive in Phase 3">
            Set alert
          </Button>
        }
      />
      <GridPageBody />
    </>
  );
}

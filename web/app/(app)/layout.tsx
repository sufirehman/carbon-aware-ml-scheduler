import { PublicShell } from "@/components/shell/public-shell";

/** The tools (Grid, Plan a job): same public navigation as every other page, on the page tone. */
export default function AppLayout({ children }: LayoutProps<"/">) {
  return (
    <PublicShell tone="page">
      <div className="mx-auto max-w-7xl px-5 py-8 md:px-10 md:py-10">{children}</div>
    </PublicShell>
  );
}

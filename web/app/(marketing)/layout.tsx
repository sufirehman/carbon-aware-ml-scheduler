import { Analytics } from "@vercel/analytics/next";
import { MarketingFooter, MarketingNav } from "@/components/shell/marketing-nav";

export default function MarketingLayout({ children }: LayoutProps<"/">) {
  return (
    <div className="flex min-h-screen flex-col bg-surface">
      <MarketingNav />
      <main className="flex-1">{children}</main>
      <MarketingFooter />
      {/* Vercel Web Analytics: cookie-free page views on the public pages only (see /privacy). */}
      <Analytics />
    </div>
  );
}

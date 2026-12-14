import { Analytics } from "@vercel/analytics/next";
import { MarketingFooter, MarketingNav } from "./marketing-nav";

/**
 * The one shell for every page in Phase V: the public top navigation, the footer and
 * cookie-free Vercel Web Analytics (see /privacy).
 */
export function PublicShell({ children, tone = "surface" }: { children: React.ReactNode; tone?: "surface" | "page" }) {
  return (
    <div className={tone === "page" ? "flex min-h-screen flex-col bg-page" : "flex min-h-screen flex-col bg-surface"}>
      <MarketingNav />
      <main className="flex-1">{children}</main>
      <MarketingFooter />
      <Analytics />
    </div>
  );
}

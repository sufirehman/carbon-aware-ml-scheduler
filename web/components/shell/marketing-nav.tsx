import Link from "next/link";
import { Logo } from "@/components/logo";
import { Button } from "@/components/ui/button";
import { FOOTER_NAV, MARKETING_NAV, TOOLS_NAV } from "./nav-items";
import { ToolsMenu } from "./tools-menu";

export function MarketingNav() {
  return (
    <header className="border-b border-line bg-surface">
      <div className="mx-auto flex h-19 max-w-7xl items-center justify-between gap-6 px-6 lg:px-10">
        <Logo />
        <nav aria-label="Main" className="hidden items-center gap-8 md:flex">
          {MARKETING_NAV.map((item) => (
            <Link key={item.href} href={item.href} className="text-[15px] text-ink-2 transition-colors hover:text-ink">
              {item.label}
            </Link>
          ))}
          <ToolsMenu />
        </nav>
        <div className="flex items-center gap-2">
          <Button asChild size="lg" className="hidden h-11 px-4 text-[15px] sm:inline-flex">
            <Link href="/beta">Join the beta</Link>
          </Button>
          {/* Phone: the links fold into a menu */}
          <details className="group relative md:hidden">
            <summary className="flex h-11 cursor-pointer list-none items-center rounded-lg border border-line px-3.5 text-[15px] text-ink [&::-webkit-details-marker]:hidden">
              Menu
            </summary>
            <nav aria-label="Main" className="absolute right-0 z-30 mt-2 flex w-60 flex-col rounded-xl border border-line bg-surface p-2 shadow-lg">
              {MARKETING_NAV.map((item) => (
                <Link key={item.href} href={item.href} className="flex h-12 items-center rounded-lg px-3 text-base text-ink hover:bg-page">
                  {item.label}
                </Link>
              ))}
              <div className="mt-1 border-t border-line px-3 pt-3 pb-1 font-mono text-[13px] tracking-wide text-ink-2 uppercase">Tools</div>
              {TOOLS_NAV.map((item) => (
                <Link key={item.href} href={item.href} className="flex h-12 items-center rounded-lg px-3 text-base text-ink hover:bg-page">
                  {item.label}
                </Link>
              ))}
            </nav>
          </details>
        </div>
      </div>
    </header>
  );
}

export function MarketingFooter() {
  return (
    <footer className="border-t border-line bg-surface">
      <div className="mx-auto flex max-w-7xl flex-col gap-4 px-6 py-8 text-sm text-ink-2 lg:px-10">
        <nav aria-label="Footer" className="flex flex-wrap gap-x-8 gap-y-2 text-[15px]">
          {FOOTER_NAV.map((item) => (
            <span key={item.href}>
              <Link href={item.href} className="text-ink hover:underline">
                {item.label}
              </Link>
              {"note" in item && <span className="text-ink-2"> · {item.note}</span>}
            </span>
          ))}
        </nav>
        <div className="flex flex-col gap-2 md:flex-row md:justify-between">
          <span>CAML-TC · Sufiyan Ul Rehman · MIT licence</span>
          <span>Prices: Octopus Energy Agile · Grid data: NESO Carbon Intensity API (CC BY 4.0), NESO Data Portal when it is down (NESO Open Data Licence) · average intensity, not marginal</span>
        </div>
      </div>
    </footer>
  );
}

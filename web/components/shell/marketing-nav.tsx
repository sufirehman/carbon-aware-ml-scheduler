import Link from "next/link";
import { Logo } from "@/components/logo";
import { Button } from "@/components/ui/button";
import { MARKETING_NAV } from "./nav-items";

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
        </nav>
        <div className="flex items-center gap-2">
          <Button asChild size="lg" className="h-11 px-4 text-[15px]">
            <Link href="/plan">Plan a job</Link>
          </Button>
          {/* Phone: the links fold into a menu */}
          <details className="group relative md:hidden">
            <summary className="flex h-11 cursor-pointer list-none items-center rounded-lg border border-line px-3.5 text-[15px] text-ink [&::-webkit-details-marker]:hidden">
              Menu
            </summary>
            <nav aria-label="Main" className="absolute right-0 z-30 mt-2 flex w-56 flex-col rounded-xl border border-line bg-surface p-2 shadow-lg">
              {MARKETING_NAV.map((item) => (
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
      <div className="mx-auto flex max-w-7xl flex-col gap-2 px-6 py-8 text-sm text-ink-2 md:flex-row md:justify-between lg:px-10">
        <span>CAML-TC · Sufiyan Ul Rehman · MIT licence</span>
        <span>Grid data: NESO Carbon Intensity API (CC BY 4.0) · average intensity, not marginal</span>
      </div>
    </footer>
  );
}

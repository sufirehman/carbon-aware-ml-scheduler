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
        <Button asChild size="lg" className="h-10 px-4 text-[15px]">
          <Link href="/plan">Plan a job</Link>
        </Button>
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

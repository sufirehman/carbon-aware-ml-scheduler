"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { cn } from "@/lib/utils";
import { Logo } from "@/components/logo";
import { APP_NAV } from "./nav-items";

function isActive(pathname: string | null, href: string) {
  return pathname != null && (pathname === href || pathname.startsWith(`${href}/`));
}

/** Reads the URL, so it must sit inside <Suspense>; the fallback is the same sidebar with no item active. */
export function AppSidebar() {
  return <SidebarView pathname={usePathname()} />;
}

export function SidebarView({ pathname }: { pathname: string | null }) {
  return (
    <>
      {/* Desktop: fixed left sidebar */}
      <aside className="sticky top-0 hidden h-screen w-58 shrink-0 flex-col border-r border-line bg-surface px-4 py-7 lg:flex">
        <div className="px-2">
          <Logo href="/home" />
        </div>
        <nav aria-label="App" className="mt-8 flex flex-col gap-1">
          {APP_NAV.map((item) => {
            const active = isActive(pathname, item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "flex h-11 items-center rounded-lg px-3 text-[15px] transition-colors outline-none focus-visible:ring-3 focus-visible:ring-ring/50",
                  active ? "bg-brand-tint font-semibold text-brand" : "text-ink hover:bg-page",
                )}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>
        <div className="mt-8 rounded-xl border border-line bg-page p-4 text-sm">
          <div className="font-semibold text-ink">Carbon signal</div>
          <div className="mt-1 text-ink-2">Average intensity, not marginal</div>
          <div className="mt-1 font-mono text-[13px] leading-relaxed text-ink-2">NESO Carbon Intensity API</div>
        </div>
      </aside>

      {/* Mobile: top bar with scrollable nav */}
      <div className="sticky top-0 z-10 border-b border-line bg-surface lg:hidden">
        <div className="flex h-14 items-center px-4">
          <Logo href="/home" />
        </div>
        <nav aria-label="App" className="flex gap-1 overflow-x-auto px-2 pb-2">
          {APP_NAV.map((item) => {
            const active = isActive(pathname, item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                aria-current={active ? "page" : undefined}
                className={cn(
                  "flex h-10 shrink-0 items-center rounded-lg px-3 text-[15px]",
                  active ? "bg-brand-tint font-semibold text-brand" : "text-ink",
                )}
              >
                {item.label}
              </Link>
            );
          })}
        </nav>
      </div>
    </>
  );
}

"use client";

import { useEffect, useState } from "react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { Menu, X } from "lucide-react";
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

      {/* Phone and tablet: top bar; the sidebar slides out from a menu button */}
      <MobileNav pathname={pathname} />
    </>
  );
}

function MobileNav({ pathname }: { pathname: string | null }) {
  const [open, setOpen] = useState(false);
  // Close after navigating, and with Escape.
  useEffect(() => setOpen(false), [pathname]);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    document.body.style.overflow = "hidden";
    return () => {
      window.removeEventListener("keydown", onKey);
      document.body.style.overflow = "";
    };
  }, [open]);

  return (
    <div className="sticky top-0 z-30 border-b border-line bg-surface lg:hidden">
      <div className="flex h-15 items-center justify-between px-4">
        <Logo href="/home" />
        <button
          type="button"
          onClick={() => setOpen(true)}
          aria-expanded={open}
          aria-controls="mobile-nav"
          className="inline-flex h-11 items-center gap-2 rounded-lg border border-line px-3.5 text-[15px] text-ink"
        >
          <Menu className="size-5" aria-hidden /> Menu
        </button>
      </div>
      {open && (
        <div className="fixed inset-0 z-40" role="dialog" aria-modal="true" aria-label="Menu">
          <button type="button" aria-label="Close menu" className="absolute inset-0 bg-ink/30" onClick={() => setOpen(false)} />
          <aside id="mobile-nav" className="absolute inset-y-0 left-0 flex w-[min(300px,85vw)] flex-col bg-surface px-4 py-5 shadow-xl">
            <div className="flex items-center justify-between px-2">
              <Logo href="/home" />
              <button type="button" onClick={() => setOpen(false)} className="grid size-11 place-items-center rounded-lg text-ink hover:bg-page" aria-label="Close menu">
                <X className="size-5" aria-hidden />
              </button>
            </div>
            <nav aria-label="App" className="mt-6 flex flex-col gap-1">
              {APP_NAV.map((item) => {
                const active = isActive(pathname, item.href);
                return (
                  <Link
                    key={item.href}
                    href={item.href}
                    onClick={() => setOpen(false)}
                    aria-current={active ? "page" : undefined}
                    className={cn("flex h-12 items-center rounded-lg px-3 text-base", active ? "bg-brand-tint font-semibold text-brand" : "text-ink hover:bg-page")}
                  >
                    {item.label}
                  </Link>
                );
              })}
            </nav>
            <div className="mt-auto rounded-xl border border-line bg-page p-4 text-sm">
              <div className="font-semibold text-ink">Carbon signal</div>
              <div className="mt-1 text-ink-2">Average intensity, not marginal</div>
              <div className="mt-1 font-mono text-[13px] text-ink-2">NESO Carbon Intensity API</div>
            </div>
          </aside>
        </div>
      )}
    </div>
  );
}

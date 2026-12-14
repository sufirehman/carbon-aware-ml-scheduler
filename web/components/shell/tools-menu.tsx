"use client";

import Link from "next/link";
import { ChevronDown } from "lucide-react";
import { DropdownMenu } from "radix-ui";
import { TOOLS_NAV } from "./nav-items";

/** "Tools" in the marketing nav: Grid and Plan a job. */
export function ToolsMenu() {
  return (
    <DropdownMenu.Root modal={false}>
      <DropdownMenu.Trigger className="inline-flex h-11 items-center gap-1 rounded-lg px-1 text-[15px] text-ink-2 transition-colors outline-none hover:text-ink focus-visible:ring-2 focus-visible:ring-brand data-[state=open]:text-ink">
        Tools <ChevronDown className="size-4" aria-hidden />
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content align="start" sideOffset={6} className="z-40 w-72 rounded-xl border border-line bg-surface p-2 shadow-lg">
          {TOOLS_NAV.map((t) => (
            <DropdownMenu.Item key={t.href} asChild>
              <Link href={t.href} className="block rounded-lg px-3 py-2.5 outline-none hover:bg-page focus:bg-page">
                <span className="block text-base font-medium text-ink">{t.label}</span>
                <span className="block text-sm text-ink-2">{t.hint}</span>
              </Link>
            </DropdownMenu.Item>
          ))}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}

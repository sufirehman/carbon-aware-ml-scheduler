import { Activity } from "lucide-react";
import Link from "next/link";

export function Logo({ href = "/" }: { href?: string }) {
  return (
    <Link href={href} className="flex items-center gap-3 rounded-lg focus-visible:ring-3 focus-visible:ring-ring/50 outline-none">
      <span className="grid size-9 place-items-center rounded-lg bg-brand text-white">
        <Activity className="size-5" strokeWidth={2.5} aria-hidden />
      </span>
      <span className="font-mono text-lg font-semibold tracking-tight whitespace-nowrap text-ink">CAML-TC</span>
    </Link>
  );
}

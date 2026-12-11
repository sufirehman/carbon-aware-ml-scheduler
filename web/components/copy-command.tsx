"use client";

import { useState } from "react";
import { Check, Copy } from "lucide-react";

export function CopyCommand({ command }: { command: string }) {
  const [copied, setCopied] = useState(false);
  return (
    <button
      type="button"
      onClick={async () => {
        await navigator.clipboard.writeText(command);
        setCopied(true);
        setTimeout(() => setCopied(false), 1500);
      }}
      className="inline-flex h-12 items-center gap-3 rounded-lg border border-line bg-page px-4 font-mono text-[15px] text-ink transition-colors hover:border-ink-2/40"
      aria-label={`Copy "${command}"`}
    >
      <span className="text-ink-2">$</span>
      {command}
      {copied ? <Check className="size-4 text-brand" aria-hidden /> : <Copy className="size-4 text-ink-2" aria-hidden />}
    </button>
  );
}

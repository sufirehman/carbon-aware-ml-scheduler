"use client";

import { useState } from "react";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { track } from "@vercel/analytics";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { HONEYPOT, MAX_TEXT, QUESTIONS, TARIFFS, WOULD_PAY, validateSignup, type Invalid } from "@/lib/waitlist";
import { cn } from "@/lib/utils";

const inputCls = "h-12 w-full min-w-0 rounded-lg border border-line bg-surface px-3.5 text-base text-ink";

type Field = Invalid["field"];

function Choice({
  name,
  options,
  value,
  onChange,
  invalid,
}: {
  name: string;
  options: readonly { value: string; label: string }[];
  value: string;
  onChange: (v: string) => void;
  invalid: boolean;
}) {
  return (
    <div className="grid grid-cols-2 gap-2 sm:flex sm:flex-wrap">
      {options.map((o) => (
        <label
          key={o.value}
          className={cn(
            "flex h-12 cursor-pointer items-center justify-center rounded-lg border px-4 text-base has-focus-visible:ring-2 has-focus-visible:ring-brand",
            value === o.value ? "border-brand bg-brand-tint font-semibold text-brand" : invalid ? "border-warn-line text-ink" : "border-line text-ink",
          )}
        >
          <input type="radio" name={name} value={o.value} checked={value === o.value} onChange={() => onChange(o.value)} className="sr-only" />
          {o.label}
        </label>
      ))}
    </div>
  );
}

export function WaitlistForm() {
  const router = useRouter();
  const [f, setF] = useState({ email: "", gpus: "", tariff: "", monthlyBill: "", wouldPay: "", consent: false, [HONEYPOT]: "" });
  const [error, setError] = useState<{ field?: Field; message: string } | null>(null);
  const [busy, setBusy] = useState(false);
  const set = (k: keyof typeof f, v: string | boolean) => setF((p) => ({ ...p, [k]: v }));
  const bad = (field: Field) => error?.field === field;

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    const checked = validateSignup(f);
    if (!checked.ok && !f[HONEYPOT]) return setError({ field: checked.field, message: checked.error });
    setBusy(true);
    setError(null);
    try {
      const res = await fetch("/api/waitlist", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(f) });
      const out = await res.json().catch(() => null);
      if (!res.ok) {
        setError({ field: out?.field, message: out?.error ?? "Something went wrong. Please try again." });
        return setBusy(false);
      }
      track("waitlist_signup"); // no answers or email: just the count
      router.push("/beta/thanks");
    } catch {
      setError({ message: "Could not reach the server. Check your connection and try again." });
      setBusy(false);
    }
  }

  return (
    <Card className="min-w-0 gap-0 rounded-2xl p-5 ring-line sm:p-8">
      <form className="grid gap-7" onSubmit={submit} noValidate>
        <label className="grid gap-1.5">
          <span className="text-[15px] font-medium text-ink">Email</span>
          <input
            className={cn(inputCls, bad("email") && "border-warn-line")}
            type="email"
            autoComplete="email"
            value={f.email}
            onChange={(e) => set("email", e.target.value)}
            aria-invalid={bad("email")}
          />
        </label>

        <label className="grid gap-1.5">
          <span className="text-[15px] font-medium text-ink">1. {QUESTIONS.gpus}</span>
          <input
            className={cn(inputCls, bad("gpus") && "border-warn-line")}
            value={f.gpus}
            maxLength={MAX_TEXT}
            placeholder="e.g. 2 × RTX 4090"
            onChange={(e) => set("gpus", e.target.value)}
            aria-invalid={bad("gpus")}
          />
        </label>

        <fieldset className="grid gap-2">
          <legend className="mb-2 text-[15px] font-medium text-ink">2. {QUESTIONS.tariff}</legend>
          <Choice name="tariff" options={TARIFFS} value={f.tariff} onChange={(v) => set("tariff", v)} invalid={bad("tariff")} />
        </fieldset>

        <label className="grid gap-1.5">
          <span className="text-[15px] font-medium text-ink">3. {QUESTIONS.monthlyBill}</span>
          <input
            className={cn(inputCls, bad("monthlyBill") && "border-warn-line")}
            value={f.monthlyBill}
            maxLength={MAX_TEXT}
            placeholder="a rough guess, or don't know"
            onChange={(e) => set("monthlyBill", e.target.value)}
            aria-invalid={bad("monthlyBill")}
          />
        </label>

        <fieldset className="grid gap-2">
          <legend className="mb-2 text-[15px] font-medium text-ink">4. {QUESTIONS.wouldPay}</legend>
          <Choice name="wouldPay" options={WOULD_PAY} value={f.wouldPay} onChange={(v) => set("wouldPay", v)} invalid={bad("wouldPay")} />
        </fieldset>

        {/* Honeypot: hidden from people and screen readers; bots that fill every field reveal themselves. */}
        <div aria-hidden className="absolute -left-[9999px] h-0 w-0 overflow-hidden">
          <label>
            Company
            <input tabIndex={-1} autoComplete="off" name={HONEYPOT} value={f[HONEYPOT]} onChange={(e) => set(HONEYPOT, e.target.value)} />
          </label>
        </div>

        <label className={cn("flex items-start gap-3 rounded-xl border p-4", bad("consent") ? "border-warn-line bg-warn-bg" : "border-line bg-page")}>
          <input type="checkbox" className="mt-1 size-5 shrink-0 accent-brand" checked={f.consent} onChange={(e) => set("consent", e.target.checked)} />
          <span className="text-[15px] leading-relaxed text-ink">
            I agree to CAML-TC storing my email and answers to contact me about the beta, as described in the{" "}
            <Link href="/privacy" className="font-semibold text-brand hover:underline">
              privacy notice
            </Link>
            . I can ask for them to be deleted at any time.
          </span>
        </label>

        {error && (
          <p className="rounded-lg border border-warn-line bg-warn-bg p-3 text-[15px] text-warn" role="alert">
            {error.message}
          </p>
        )}
        <Button type="submit" className="h-12 text-base font-semibold" disabled={busy}>
          {busy ? "Joining…" : "Join the beta"}
        </Button>
      </form>
    </Card>
  );
}

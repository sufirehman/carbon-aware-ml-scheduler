import type { Metadata } from "next";
import Link from "next/link";
import { WaitlistForm } from "@/components/waitlist/waitlist-form";

export const metadata: Metadata = {
  title: "Join the beta",
  description: "CAML-TC beta for people who run their own GPUs: free Pro for life for the first 20 beta testers.",
};

export default function BetaPage() {
  return (
    <section className="mx-auto grid max-w-7xl gap-10 px-6 py-12 lg:grid-cols-[minmax(0,1fr)_minmax(0,640px)] lg:px-10 lg:py-16">
      <div>
        <h1 className="text-4xl font-bold tracking-tight text-ink">Join the beta</h1>
        <p className="mt-4 text-lg leading-relaxed text-ink-2">
          CAML-TC is for people who run their own GPUs and pay their own electricity bill. Four quick questions help decide what gets
          built first.
        </p>
        <ul className="mt-6 space-y-3 text-[15px] leading-relaxed text-ink">
          <li>Free Pro for life for the first 20 beta testers.</li>
          <li>We email you when the beta opens. No newsletters, and we never sell your data.</li>
          <li>
            Savings need a time-of-use tariff such as Octopus Agile. On a fixed rate, CAML-TC can measure and report, not save.
          </li>
        </ul>
        <p className="mt-6 text-[15px] text-ink-2">
          Not sure yet?{" "}
          <Link href="/calculator" className="font-semibold text-brand hover:underline">
            See what your GPU costs to run
          </Link>
          .
        </p>
      </div>
      <WaitlistForm />
    </section>
  );
}

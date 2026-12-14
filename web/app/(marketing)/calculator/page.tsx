import type { Metadata } from "next";
import { Suspense } from "react";
import { CalculatorBody } from "@/components/calculator/calculator-page";

export const metadata: Metadata = {
  title: "What does your GPU cost to run?",
  description: "Price a GPU job against live Octopus Agile half-hourly prices: start now vs the cheapest window before your deadline.",
};

export default function CalculatorPage() {
  return (
    <section className="mx-auto max-w-7xl px-6 py-12 lg:px-10 lg:py-16">
      <h1 className="text-4xl font-bold tracking-tight text-ink">What does your GPU cost to run?</h1>
      <p className="mt-3 max-w-3xl text-lg leading-relaxed text-ink-2">
        Price a job on live Octopus Agile prices for your region: starting now, against the cheapest time before your deadline. On a
        fixed tariff, see what it costs and why timing can&apos;t change it.
      </p>
      <div className="mt-10">
        {/* The inputs live in the URL (shareable), so the body renders on the client. */}
        <Suspense fallback={<div className="h-[720px] animate-pulse rounded-2xl bg-page" aria-label="Loading calculator" />}>
          <CalculatorBody />
        </Suspense>
      </div>
    </section>
  );
}

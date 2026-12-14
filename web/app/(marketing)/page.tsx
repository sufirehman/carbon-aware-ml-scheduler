import Link from "next/link";
import { Button } from "@/components/ui/button";
import { AgileCard } from "@/components/landing/agile-card";
import { WaitlistForm } from "@/components/waitlist/waitlist-form";

/* The copy below is the spec's "Landing page copy" section (docs/PRODUCT_SPEC_V2.md), word for word. */

const STEPS = [
  "Install the open-source agent on your GPU machine.",
  "Tell it your tariff. Octopus Agile works out of the box.",
  "Run jobs with a deadline. CAML-TC picks the cheapest hours, pauses through price spikes and shows you the £ saved.",
];

const BUILT_FOR = [
  "home AI rigs running local LLMs and fine-tunes",
  "small teams with their own GPU servers",
  "GPU hosts who want to know profit after electricity",
];

const FAQ = [
  {
    q: "Does it work on a fixed-rate tariff?",
    a: "It measures and reports, but it can't save money: savings need a tariff whose price changes through the day.",
  },
  {
    q: "Does it work with cloud GPUs?",
    a: "No. Cloud prices don't change by the hour, so there's nothing to save.",
  },
  {
    q: "Is it safe to run on my machine?",
    a: "The agent is open source, never runs remote commands, and has a dry-run mode that only recommends. Any power limit it sets is undone when it stops.",
  },
  {
    q: "What about carbon?",
    a: "Cheaper hours are often cleaner hours. CAML-TC shows CO₂ saved too, using live UK grid data.",
  },
  {
    q: "Who's behind it?",
    a: "Sufiyan Ul Rehman, an AI researcher and computing lecturer at universities in London. CAML-TC grew out of his peer-reviewed research on carbon-aware scheduling for machine learning, published at IEEE EEEIC 2026.",
  },
];

export default function LandingPage() {
  return (
    <>
      {/* Hero */}
      <section className="mx-auto grid max-w-7xl items-center gap-12 px-6 pt-16 pb-16 lg:grid-cols-[1fr_minmax(0,560px)] lg:px-10 lg:pt-18">
        <div>
          <h1 className="text-5xl leading-[1.05] font-bold tracking-tight text-ink md:text-6xl">
            Your GPUs, on the cheapest power. <span className="text-brand">Automatically.</span>
          </h1>
          <p className="mt-6 max-w-xl text-lg leading-relaxed text-ink-2">
            CAML-TC measures what your GPUs really cost to run, then shifts, pauses and power-limits your jobs into the cheapest hours of
            your electricity tariff. Same work. Smaller bill. No babysitting.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Button asChild className="h-12 px-6 text-base">
              <Link href="#join">Join the beta (free Pro for the first 20)</Link>
            </Button>
            <Button asChild variant="outline" className="h-12 px-6 text-base">
              <Link href="/calculator">What does my GPU cost to run? (calculator)</Link>
            </Button>
          </div>
        </div>
        <AgileCard />
      </section>

      {/* How it works */}
      <section id="how-it-works" className="border-y border-line bg-page">
        <div className="mx-auto max-w-7xl px-6 py-20 lg:px-10">
          <h2 className="text-4xl leading-tight font-bold tracking-tight text-ink">How it works</h2>
          <ol className="mt-10 grid gap-5 md:grid-cols-3">
            {STEPS.map((s, i) => (
              <li key={s} className="rounded-2xl border border-line bg-surface p-6">
                <div className="font-mono text-[13px] font-medium tracking-wide text-brand">0{i + 1}</div>
                <p className="mt-3 text-lg leading-relaxed text-ink">{s}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* Built for */}
      <section className="mx-auto max-w-7xl px-6 py-20 lg:px-10">
        <h2 className="text-4xl leading-tight font-bold tracking-tight text-ink">Built for</h2>
        <ul className="mt-8 grid gap-5 md:grid-cols-3">
          {BUILT_FOR.map((b) => (
            <li key={b} className="rounded-2xl border border-line bg-page p-6 text-lg leading-relaxed text-ink first-letter:uppercase">
              {b}
            </li>
          ))}
        </ul>
      </section>

      {/* FAQ */}
      <section className="mx-auto max-w-7xl px-6 pb-20 lg:px-10">
        <h2 className="text-4xl leading-tight font-bold tracking-tight text-ink">FAQ</h2>
        <dl className="mt-8 grid gap-x-10 md:grid-cols-2">
          {FAQ.map((f) => (
            <div key={f.q} className="border-t border-line py-6">
              <dt className="text-lg font-semibold text-ink">{f.q}</dt>
              <dd className="mt-2 text-base leading-relaxed text-ink-2">{f.a}</dd>
            </div>
          ))}
        </dl>
      </section>

      {/* Waitlist */}
      <section id="join" className="scroll-mt-6 border-t border-brand-line bg-brand-tint">
        <div className="mx-auto grid max-w-7xl gap-10 px-6 py-16 lg:grid-cols-[minmax(0,1fr)_minmax(0,640px)] lg:px-10">
          <div>
            <h2 className="text-4xl leading-tight font-bold tracking-tight text-ink">Join the beta</h2>
            <p className="mt-4 text-lg leading-relaxed text-ink-2">Free Pro for the first 20.</p>
          </div>
          <WaitlistForm />
        </div>
      </section>
    </>
  );
}

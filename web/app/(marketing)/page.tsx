import Link from "next/link";
import { Button } from "@/components/ui/button";
import { LandingGridCard } from "@/components/grid/grid-views";
import { CopyCommand } from "@/components/copy-command";

const WORKS_WITH = ["PyTorch", "Any Python script", "CodeCarbon", "NESO Carbon Intensity API"];

const STEPS = [
  { n: "01", tag: "See", title: "Know when the grid is clean", body: "48-hour forecast for your region, with the cleanest blocks ranked and the generation mix." },
  { n: "02", tag: "Plan", title: "Describe the job once", body: "GPUs, hours, deadline, can it pause. Get a plan with expected carbon, cost and confidence." },
  { n: "03", tag: "Run", title: "Let the plan run itself", body: "A callback pauses, resumes or power-caps training as the grid changes, and still meets your deadline." },
  { n: "04", tag: "Account", title: "Prove what you saved", body: "Every run in a ledger: kWh, kgCO₂e and £, against running it immediately. Export for papers and reports." },
];

const SNIPPET = `from camltc import CarbonScheduler

plan = CarbonScheduler(duration_minutes=240, power_kw=1.8).recommend()
print(plan.best_window, plan.carbon_saving_pct)  # % saved vs running now`;

export default function LandingPage() {
  return (
    <>
      {/* Hero */}
      <section className="mx-auto grid max-w-7xl items-center gap-12 px-6 pt-16 pb-16 lg:grid-cols-[1fr_minmax(0,560px)] lg:px-10 lg:pt-18">
        <div>
          <span className="inline-flex items-center gap-2 rounded-full border border-brand-line bg-brand-tint px-3 py-1 font-mono text-[13px] text-brand">
            <span aria-hidden className="size-2 rounded-full bg-brand" />
            GB grid data · NESO Carbon Intensity API
          </span>
          <h1 className="mt-6 text-5xl leading-[1.05] font-bold tracking-tight text-ink md:text-6xl">
            Train the same model.
            <br />
            <span className="text-brand">Emit less. Pay less.</span>
          </h1>
          <p className="mt-6 max-w-xl text-lg leading-relaxed text-ink-2">
            CAML-TC plans your GPU jobs around the electricity grid, pauses and resumes them as carbon rises and falls,
            and records the energy, CO₂ and cost of every run.
          </p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Button asChild className="h-12 px-6 text-base">
              <Link href="/plan">Plan a job, no sign-up</Link>
            </Button>
            <CopyCommand command="pip install caml-tc" />
          </div>
          <p className="mt-6 font-mono text-[13px] text-ink-2">Peer-reviewed · IEEE EEEIC 2026 · MIT licensed · Python 3.9+</p>
        </div>
        <LandingGridCard />
      </section>

      {/* Works with */}
      <section className="border-y border-line bg-page">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-center gap-x-10 gap-y-3 px-6 py-6 text-[15px] text-ink-2 lg:px-10">
          <span className="font-mono text-[13px] tracking-widest uppercase">Works with</span>
          {WORKS_WITH.map((w) => (
            <span key={w} className="text-ink">
              {w}
            </span>
          ))}
        </div>
      </section>

      {/* How it works */}
      <section id="how-it-works" className="mx-auto max-w-7xl px-6 py-20 lg:px-10">
        <div className="font-mono text-[13px] tracking-widest text-brand uppercase">How it works</div>
        <h2 className="mt-3 max-w-3xl text-4xl leading-tight font-bold tracking-tight text-ink">
          From grid forecast to finished run, without babysitting the job.
        </h2>
        <div className="mt-10 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map((s) => (
            <div key={s.n} className="rounded-2xl border border-line bg-surface p-6">
              <div className="font-mono text-[13px] font-medium tracking-wide text-brand uppercase">
                {s.n} · {s.tag}
              </div>
              <h3 className="mt-3 text-xl leading-snug font-semibold text-ink">{s.title}</h3>
              <p className="mt-2 text-[15px] leading-relaxed text-ink-2">{s.body}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Developers */}
      <section className="mx-auto grid max-w-7xl items-center gap-10 px-6 pb-20 lg:grid-cols-[1fr_minmax(0,720px)] lg:px-10">
        <div>
          <div className="font-mono text-[13px] tracking-widest text-brand uppercase">For developers</div>
          <h2 className="mt-3 text-4xl leading-tight font-bold tracking-tight text-ink">A few lines in your training script.</h2>
          <p className="mt-4 text-lg leading-relaxed text-ink-2">
            Ask for the cleanest window before you start. Pause-and-resume callbacks for Lightning, Hugging Face and
            Keras are on the roadmap.
          </p>
          <Link href="/docs" className="mt-5 inline-block text-[15px] font-semibold text-brand hover:underline">
            Read the quickstart →
          </Link>
        </div>
        <pre className="overflow-x-auto rounded-2xl bg-ink p-7 font-mono text-[14px] leading-7 text-slate-100">
          <code>{SNIPPET}</code>
        </pre>
      </section>

      {/* CodeCarbon CTA */}
      <section className="border-t border-brand-line bg-brand-tint">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-6 px-6 py-14 lg:px-10">
          <div>
            <h2 className="text-3xl font-bold tracking-tight text-ink">See what your past runs would have saved.</h2>
            <p className="mt-2 text-lg text-ink-2">Drop in a CodeCarbon emissions.csv. Free, no account. Coming soon.</p>
          </div>
          <div className="flex gap-3">
            <Button asChild variant="outline" className="h-12 px-6 text-base">
              <Link href="/pricing">See pricing</Link>
            </Button>
          </div>
        </div>
      </section>
    </>
  );
}

import Link from "next/link";
import { Button } from "@/components/ui/button";
import { LandingGridCard } from "@/components/grid/grid-views";
import { CopyCommand } from "@/components/copy-command";
import { INSTALL_PLAN_JOB } from "@/lib/plan-form";

const WORKS_WITH = ["PyTorch", "Any Python script", "CodeCarbon", "NESO Carbon Intensity API"];

const STEPS = [
  { n: "01", tag: "See", title: "Know when the grid is clean", body: "48-hour forecast for your region, with the cleanest blocks ranked and the generation mix." },
  { n: "02", tag: "Plan", title: "Describe the job once", body: "GPUs, hours, deadline, can it pause. Get a plan with expected carbon, cost and confidence." },
  { n: "03", tag: "Run", title: "Let the plan run itself", body: "A callback pauses, resumes or power-caps training as the grid changes, and still meets your deadline." },
  { n: "04", tag: "Account", title: "Prove what you saved", body: "Every run in a ledger: kWh, kgCO₂e and £, against running it immediately. Export for papers and reports." },
];

const SNIPPET = `from datetime import datetime, timedelta, timezone
import camltc

# A pausable 14h job on 4 A100s in South England, due in 36 hours
due = datetime.now(timezone.utc) + timedelta(hours=36)
plan = camltc.plan_job(compute_hours=14, gpu="a100", gpu_count=4,
                       interruptible=True, deadline=due, region_id=12)

best = plan["options"][plan["recommended"]]
print(best["segments"])            # when to run, and when to pause
print(best["savings_vs_run_now"])  # kgCO2e and £, against starting now`;

const FEATURES = [
  {
    title: "Pauses when the grid gets dirty",
    body: "Long runs are split across the cleanest slots before your deadline, resuming from checkpoints. The split plan is live on Plan a job.",
    status: "Plan: live",
    visual: "split",
  },
  {
    title: "Knows if the whole run stays clean",
    body: "Not just a good start time: the chance the run's average stays under your limit, from forecast error measured by lead time.",
    status: "Coming in Phase 2",
    visual: "confidence",
  },
  {
    title: "Every run, accounted for",
    body: "Measured GPU power, carbon and cost for every run, against running it immediately. Ready for a paper, a grant report or your manager.",
    status: "Coming in Phase 3",
    visual: "ledger",
  },
] as const;

/** A schematic, not data: no numbers, so nothing to mistake for a result. */
function FeatureVisual({ kind }: { kind: (typeof FEATURES)[number]["visual"] }) {
  if (kind === "split")
    return (
      <div aria-hidden>
        <div className="flex h-9 gap-0.5 overflow-hidden rounded-lg">
          <span className="w-[22%] bg-brand" />
          <span className="w-[14%] bg-line" />
          <span className="w-[28%] bg-brand" />
          <span className="w-[20%] bg-line" />
          <span className="w-[16%] bg-brand" />
        </div>
        <div className="mt-2.5 flex gap-5 font-mono text-[13px] text-ink-2">
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2.5 rounded-sm bg-brand" /> running
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2.5 rounded-sm bg-line" /> paused
          </span>
        </div>
      </div>
    );
  if (kind === "confidence")
    return (
      <div aria-hidden className="space-y-2.5">
        <div className="h-3 rounded-full bg-line" />
        <div className="font-mono text-[13px] text-ink-2">chance of staying under your limit · measured, not guessed</div>
      </div>
    );
  return (
    <div aria-hidden className="overflow-hidden rounded-lg border border-line bg-surface font-mono text-[13px] text-ink-2">
      <div className="grid grid-cols-3 border-b border-line px-3 py-2">
        <span>job</span>
        <span className="text-right">kgCO₂e</span>
        <span className="text-right">vs now</span>
      </div>
      {[0, 1].map((i) => (
        <div key={i} className="grid grid-cols-3 items-center px-3 py-2.5">
          <span className="h-2 w-16 rounded bg-line" />
          <span className="ml-auto h-2 w-8 rounded bg-line" />
          <span className="ml-auto h-2 w-8 rounded bg-brand-line" />
        </div>
      ))}
    </div>
  );
}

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

      {/* Features */}
      <section className="mx-auto max-w-7xl px-6 pb-20 lg:px-10">
        <div className="grid gap-5 lg:grid-cols-3">
          {FEATURES.map((f) => (
            <div key={f.title} className="flex flex-col rounded-2xl border border-line bg-page p-7">
              <div className="flex flex-wrap items-start justify-between gap-2">
                <h3 className="text-xl font-semibold text-ink">{f.title}</h3>
              </div>
              <span className="mt-2 w-fit rounded-md border border-line bg-surface px-2 py-0.5 font-mono text-[13px] text-ink-2">{f.status}</span>
              <p className="mt-3 text-[15px] leading-relaxed text-ink-2">{f.body}</p>
              <div className="mt-auto pt-6">
                <FeatureVisual kind={f.visual} />
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Developers */}
      <section className="mx-auto grid max-w-7xl items-center gap-10 px-6 pb-20 lg:grid-cols-[1fr_minmax(0,720px)] lg:px-10">
        <div>
          <div className="font-mono text-[13px] tracking-widest text-brand uppercase">For developers</div>
          <h2 className="mt-3 text-4xl leading-tight font-bold tracking-tight text-ink">Plan from Python before you start.</h2>
          <p className="mt-4 text-lg leading-relaxed text-ink-2">
            The same planner as Plan a job: run now, best window and split plan, with kWh, CO₂ and £ against starting
            now. Pause-and-resume callbacks for Lightning, Hugging Face and Keras follow in Phase 2.
          </p>
          <p className="mt-4 font-mono text-[13px] break-all text-ink-2">{INSTALL_PLAN_JOB}</p>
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
            <p className="mt-2 text-lg text-ink-2">Drop in a CodeCarbon emissions.csv. Free, no account, nothing leaves your browser.</p>
          </div>
          <div className="flex flex-wrap gap-3">
            <Button disabled className="h-12 px-6 text-base" title="Coming soon">
              Upload emissions.csv · coming soon
            </Button>
            <Button asChild variant="outline" className="h-12 px-6 text-base">
              <Link href="/pricing">See pricing</Link>
            </Button>
          </div>
        </div>
      </section>
    </>
  );
}

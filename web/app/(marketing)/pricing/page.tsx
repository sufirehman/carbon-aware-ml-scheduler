import type { Metadata } from "next";

export const metadata: Metadata = { title: "Pricing" };

const TIERS = [
  { name: "Free", who: "Students, individual researchers", includes: "Grid, Planner, callbacks and CLI, CodeCarbon import, local ledger" },
  { name: "Pro", who: "Independent ML engineers, PhD students with GPUs", includes: "Hosted ledger, alerts, reports, measured energy, power capping, price co-optimisation" },
  { name: "Team", who: "Research groups, startups", includes: "Workspaces, budgets, policies, Slurm/K8s/cloud hooks, API and webhooks" },
  { name: "Enterprise", who: "University HPC, companies", includes: "SSO, audit log, on-prem, custom reporting" },
];

export default function PricingPage() {
  return (
    <section className="mx-auto max-w-7xl px-6 py-16 lg:px-10">
      <h1 className="text-4xl font-bold tracking-tight text-ink">Pricing</h1>
      <p className="mt-3 max-w-2xl text-lg text-ink-2">
        The pip library, the Grid page and single-job planning stay free and open source. Paid tiers are not on sale
        yet; prices will be announced before anything is charged.
      </p>
      <div className="mt-10 grid gap-5 md:grid-cols-2 lg:grid-cols-4">
        {TIERS.map((t) => (
          <div key={t.name} className="flex flex-col rounded-2xl border border-line bg-surface p-6">
            <h2 className="text-xl font-semibold text-ink">{t.name}</h2>
            <p className="mt-1 text-[15px] text-ink-2">{t.who}</p>
            <p className="mt-4 text-[15px] leading-relaxed text-ink">{t.includes}</p>
            <p className="mt-auto pt-6 font-mono text-[13px] text-ink-2">{t.name === "Free" ? "Free" : "Waitlist: coming soon"}</p>
          </div>
        ))}
      </div>
    </section>
  );
}

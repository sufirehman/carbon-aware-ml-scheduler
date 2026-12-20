import type { Metadata } from "next";

export const metadata: Metadata = { title: "Docs" };

const QUICKSTART = `pip install caml-tc

from camltc import CarbonScheduler

# A 4-hour job on 4x A100 (1.6 kW) plus a 0.2 kW host, in London (NESO region 13)
result = CarbonScheduler(duration_minutes=240, power_kw=1.8, region_id=13).recommend()
print(result.best_window)          # start and end of the recommended window
print(result.carbon_saving_pct)    # % saved against starting now
print(result.data_source)          # "live" or "cached"`;

export default function DocsPage() {
  return (
    <section className="mx-auto max-w-3xl px-6 py-16">
      <h1 className="text-4xl font-bold tracking-tight text-ink">Docs</h1>
      <h2 className="mt-10 text-2xl font-semibold text-ink">Quickstart</h2>
      <pre className="mt-4 overflow-x-auto rounded-2xl bg-ink p-6 font-mono text-[14px] leading-7 text-slate-100">
        <code>{QUICKSTART}</code>
      </pre>
      <h2 className="mt-12 text-2xl font-semibold text-ink">Method and limits</h2>
      <ul className="mt-4 list-disc space-y-3 pl-5 text-[16px] leading-relaxed text-ink-2">
        <li>
          The carbon signal is <strong className="text-ink">average</strong> carbon intensity from the NESO Carbon
          Intensity API (CC BY 4.0), not marginal intensity. When that API is down, the same NESO forecasts come from the NESO
          Data Portal (NESO Open Data Licence), and the grid page says so.
        </li>
        <li>Forecasts cover the next 48 hours in half-hour slots, for GB, the 14 DNO regions, or an outward postcode.</li>
        <li>Savings are always measured against running the job now, never against the worst window.</li>
        <li>
          Energy is estimated from GPU rated power plus a host overhead per machine (CPU, RAM, cooling; editable,
          0 leaves it out) until measured power (NVML or CodeCarbon) is available, and is labelled as an estimate.
        </li>
        <li>If the API cannot be reached, a cached forecast is used and labelled “cached”.</li>
      </ul>
      <h2 className="mt-12 text-2xl font-semibold text-ink">Integrations</h2>
      <p className="mt-4 text-[16px] leading-relaxed text-ink-2">
        Callbacks for PyTorch Lightning, Hugging Face Trainer and Keras, and a <code className="font-mono">camltc run</code>{" "}
        wrapper for any script, are on the roadmap.
      </p>
    </section>
  );
}

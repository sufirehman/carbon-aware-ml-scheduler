/**
 * The landing page and the calculator use Octopus prices and the hardware table only: they must
 * keep working when NESO (Carbon Intensity API or Data Portal) is down. This walks their static
 * import graph, including the API routes they fetch, and fails if any file in it reaches NESO
 * or the carbon tables.
 */
import { existsSync, readFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");

const ENTRIES = {
  landing: ["app/(marketing)/page.tsx"],
  calculator: ["app/(marketing)/calculator/page.tsx"],
  shared: ["app/layout.tsx", "app/(marketing)/layout.tsx"],
  // The routes those pages fetch.
  routes: ["app/api/prices/route.ts", "app/api/prices/history/route.ts", "app/api/hardware/route.ts"],
};

const FORBIDDEN = [
  /carbonintensity\.org\.uk/,
  /neso\.energy/,
  /\/api\/snapshot/,
  /\/api\/heatmap/,
  /forecast_log/,
  /generation_mix/,
  /forecast-log|neso-portal|server\/snapshot|server\/heatmap|server\/postcode/,
];

/** Generated OpenAPI types: declarations only, no runtime code (its doc strings mention every route). */
const TYPES_ONLY = new Set([join(WEB, "lib/api-types.ts")]);

function resolveImport(from: string, spec: string): string | null {
  let base: string;
  if (spec.startsWith("@/")) base = join(WEB, spec.slice(2));
  else if (spec.startsWith(".")) base = resolve(dirname(from), spec);
  else return null; // a package
  for (const candidate of [base, `${base}.ts`, `${base}.tsx`, join(base, "index.ts"), join(base, "index.tsx")]) {
    if (/\.(ts|tsx)$/.test(candidate) && existsSync(candidate)) return candidate;
  }
  return null; // JSON, CSS and the like
}

function graph(entries: string[]): Map<string, string> {
  const files = new Map<string, string>();
  const queue = entries.map((e) => join(WEB, e));
  while (queue.length) {
    const file = queue.pop()!;
    if (files.has(file) || TYPES_ONLY.has(file)) continue;
    const text = readFileSync(file, "utf8");
    files.set(file, text);
    for (const m of text.matchAll(/(?:from|import)\s*\(?\s*["']([^"']+)["']/g)) {
      const next = resolveImport(file, m[1]);
      if (next) queue.push(next);
    }
  }
  return files;
}

describe("landing page and calculator never depend on NESO", () => {
  const files = graph(Object.values(ENTRIES).flat());

  it("walks a real graph (sanity)", () => {
    const names = [...files.keys()].map((f) => relative(WEB, f).replaceAll("\\", "/"));
    expect(names).toContain("components/landing/agile-card.tsx");
    expect(names).toContain("components/calculator/calculator-page.tsx");
    expect(names).toContain("lib/server/prices.ts");
    expect([...files.values()].some((t) => t.includes("api.octopus.energy"))).toBe(true);
  });

  it.each(FORBIDDEN.map((re) => [re.source, re]))("no file in the graph matches %s", (_name, re) => {
    const hits = [...files].filter(([, text]) => re.test(text)).map(([f]) => relative(WEB, f));
    expect(hits).toEqual([]);
  });
});

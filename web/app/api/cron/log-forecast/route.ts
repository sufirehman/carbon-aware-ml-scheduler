import { timingSafeEqual } from "node:crypto";
import { after } from "next/server";
import { logForecast, NesoUnavailable, type LogResult } from "@/lib/server/forecast-log";

/**
 * POST /api/cron/log-forecast: log the live NESO 48h forecast (national, then the 14 regions,
 * mix and history top-up) to Neon, from the Carbon Intensity API or, when it fails, the NESO
 * Data Portal (see lib/server/forecast-log.ts for the order and the backoff). Called every 30 min
 * by cron-job.org (30 s timeout); GitHub Actions is the backup. See docs/OPERATIONS.md.
 *
 * Upstream outages are not our fault and fix themselves, so they never return 5xx: cron-job.org
 * disables a job after 25+ failures in a row. 5xx means a fault in our code or the database.
 *
 * Auth: `Authorization: Bearer <CRON_SECRET>`. With CRON_SECRET unset the endpoint refuses
 * every request.
 *
 * cron-job.org calls it with ?wait=1 (docs/OPERATIONS.md): without it, logging silently stopped
 * on Vercel (19 Dec 2026, 19:34), and after() completing there is not yet proven. Without
 * ?wait=1 it answers 202 straight after auth and logs after the response (Next's after(), i.e.
 * Vercel's waitUntil).
 * Each step's duration and outcome goes to the Vercel logs as a `log-forecast` line; the national
 * step and the final line name the source used (source=neso or source=neso-portal).
 *   ?force=1  log even if a national fetch was logged in the last 20 minutes
 *   ?wait=1   run synchronously and return the result. Must fit cron-job.org's 30 s timeout:
 *             normally a few seconds; while NESO is failing the API backs off (one attempt),
 *             so at most ~18 s for the national step
 *
 * 202 accepted | with ?wait=1: 200 logged / 200 skipped / 200 upstream_unavailable (both NESO
 * sources down, nothing written, the next run retries) / 500 internal (our code or the database)
 * | 401 bad secret | 503 not configured
 */
// Covers the work done after the response too. Worst cases: API up but slow, national ~26 s +
// secondary ~17 s; API down, national ~26 s + portal 10 s, then portal regional 1 s + 10 s.
export const maxDuration = 60;

function authorised(request: Request, secret: string): boolean {
  const header = request.headers.get("authorization") ?? "";
  const given = Buffer.from(header);
  const expected = Buffer.from(`Bearer ${secret}`);
  return given.length === expected.length && timingSafeEqual(given, expected);
}

const log = (msg: string) => console.log(`log-forecast ${msg}`);

/** Run the logger, logging each step; never throws. Errors are reduced to safe text. */
type Failure = { status: "upstream_unavailable" | "failed"; error: string; detail?: string };

async function run(databaseUrl: string, force: boolean): Promise<{ status: number; body: LogResult | Failure }> {
  const t0 = performance.now();
  try {
    const result = await logForecast(databaseUrl, {
      force,
      onStep: (step, ms, outcome) => log(`step=${step} ms=${ms} ${outcome}`),
    });
    const source = result.status === "logged" ? ` source=${result.source}` : "";
    log(`done status=${result.status}${source} total_ms=${result.timings_ms.total}`);
    return { status: 200, body: result };
  } catch (e) {
    const ms = Math.round(performance.now() - t0);
    if (e instanceof NesoUnavailable) {
      // Both sources failed; the message names each source's error (no secrets in it). Not a fault.
      log(`done status=upstream_unavailable total_ms=${ms} error=${JSON.stringify(e.message)}`);
      return {
        status: 200,
        body: { status: "upstream_unavailable", error: e.message, detail: "nothing written; the next scheduled run retries" },
      };
    }
    // Our code or the database. Driver errors can echo connection details: log and return only the type.
    const kind = e instanceof Error ? e.name : "error";
    console.error(`log-forecast done status=failed reason=internal (${kind}) total_ms=${ms}`);
    return { status: 500, body: { status: "failed", error: `internal error (${kind})` } };
  }
}

export async function POST(request: Request) {
  const secret = process.env.CRON_SECRET;
  const databaseUrl = process.env.DATABASE_URL;
  if (!secret || !databaseUrl) {
    return Response.json({ error: "not configured: CRON_SECRET and DATABASE_URL must be set" }, { status: 503 });
  }
  if (!authorised(request, secret)) {
    return Response.json({ error: "unauthorised" }, { status: 401 });
  }

  const params = new URL(request.url).searchParams;
  const force = params.get("force") === "1";
  if (params.get("wait") === "1") {
    const { status, body } = await run(databaseUrl, force);
    return Response.json(body, { status });
  }

  log(`accepted force=${force}`);
  after(() => run(databaseUrl, force));
  return Response.json(
    { status: "accepted", force, detail: "logging runs after this response; each step is in the Vercel logs (log-forecast)" },
    { status: 202 },
  );
}

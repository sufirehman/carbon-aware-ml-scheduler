import { timingSafeEqual } from "node:crypto";
import { logForecast, NesoUnavailable } from "@/lib/server/forecast-log";

/**
 * POST /api/cron/log-forecast: log the live NESO 48h forecast and generation mix to Neon.
 * Called every 30 min by an external scheduler (cron-job.org); GitHub Actions is the backup.
 *
 * Auth: `Authorization: Bearer <CRON_SECRET>`. With CRON_SECRET unset the endpoint refuses
 * every request. `?force=1` logs even if a fetch was logged in the last 20 minutes.
 *
 * 200 logged | 200 skipped | 401 bad secret | 502 NESO down (nothing written)
 * 503 not configured | 500 database error
 */
export const maxDuration = 30;

function authorised(request: Request, secret: string): boolean {
  const header = request.headers.get("authorization") ?? "";
  const given = Buffer.from(header);
  const expected = Buffer.from(`Bearer ${secret}`);
  return given.length === expected.length && timingSafeEqual(given, expected);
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

  const force = new URL(request.url).searchParams.get("force") === "1";
  try {
    return Response.json(await logForecast(databaseUrl, { force }));
  } catch (e) {
    if (e instanceof NesoUnavailable) {
      return Response.json({ status: "failed", error: e.message }, { status: 502 });
    }
    // Driver errors can echo connection details: log and return only the error type.
    const kind = e instanceof Error ? e.name : "error";
    console.error(`log-forecast: database error (${kind})`);
    return Response.json({ status: "failed", error: `database error (${kind})` }, { status: 500 });
  }
}

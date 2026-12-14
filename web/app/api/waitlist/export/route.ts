import { createHash, timingSafeEqual } from "node:crypto";
import { listSignups } from "@/lib/server/waitlist";
import { toCsv } from "@/lib/waitlist";

/**
 * GET /api/waitlist/export: every sign-up as CSV, for the owner only.
 * Auth: `Authorization: Bearer <WAITLIST_EXPORT_TOKEN>` (a server-side env var, never sent to the
 * browser). With the token unset, the endpoint refuses every request.
 *   curl -H "Authorization: Bearer $WAITLIST_EXPORT_TOKEN" https://<site>/api/waitlist/export -o waitlist.csv
 * 200 CSV | 401 bad token | 503 not configured / database down
 */
const digest = (s: string) => createHash("sha256").update(s).digest();

function authorised(request: Request, token: string): boolean {
  // Compare fixed-length digests so neither the length nor the content leaks through timing.
  return timingSafeEqual(digest(request.headers.get("authorization") ?? ""), digest(`Bearer ${token}`));
}

export async function GET(request: Request) {
  const token = process.env.WAITLIST_EXPORT_TOKEN;
  const url = process.env.DATABASE_URL;
  if (!token || token.length < 16 || !url) return Response.json({ error: "Export is not configured." }, { status: 503 });
  if (!authorised(request, token)) return Response.json({ error: "Unauthorised." }, { status: 401 });
  try {
    const csv = toCsv(await listSignups(url));
    const day = new Date().toISOString().slice(0, 10);
    return new Response(csv, {
      headers: {
        "content-type": "text/csv; charset=utf-8",
        "content-disposition": `attachment; filename="caml-tc-waitlist-${day}.csv"`,
        "cache-control": "no-store",
      },
    });
  } catch (e) {
    console.error(`waitlist export: failed (${e instanceof Error ? e.name : "error"})`);
    return Response.json({ error: "Database unavailable." }, { status: 503 });
  }
}

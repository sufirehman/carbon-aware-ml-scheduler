import { loadSnapshot } from "@/lib/server/snapshot";

/**
 * GET /api/snapshot: the latest 48h national forecast from Neon, in the shape snapshot.json had.
 * Cached for 300 s (see loadSnapshot). Falls back to a bundled snapshot labelled "cached"
 * when the database is unreachable.
 */
export async function GET() {
  return Response.json(await loadSnapshot());
}

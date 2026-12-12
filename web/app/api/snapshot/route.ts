import { loadSnapshot } from "@/lib/server/snapshot";
import { regionForPostcode } from "@/lib/server/postcode";
import { parsePostcode, parseRegion } from "@/lib/regions";

/**
 * GET /api/snapshot[?region=1..14 | ?postcode=SW1A]: the latest logged 48h forecast from Neon,
 * with generation mix and the estimated uncertainty band. Cached 300 s per region (loadSnapshot).
 * Falls back to the bundled national snapshot, labelled "cached", when the database is unreachable.
 */
export async function GET(request: Request) {
  const params = new URL(request.url).searchParams;
  const rawPostcode = params.get("postcode");
  if (rawPostcode) {
    const outward = parsePostcode(rawPostcode);
    if (!outward) return Response.json({ error: `Not a UK postcode: ${rawPostcode}` }, { status: 422 });
    let match: { id: number; name: string } | null;
    try {
      match = await regionForPostcode(outward);
    } catch {
      return Response.json({ error: "Postcode lookup unavailable (NESO)" }, { status: 503 });
    }
    if (!match) return Response.json({ error: `No NESO region for postcode ${outward}` }, { status: 404 });
    const snap = await loadSnapshot(match.id);
    return Response.json({ ...snap, region: `${snap.region} · ${outward}`, region_id: match.id });
  }
  const region = parseRegion(params.get("region"));
  return Response.json({ ...(await loadSnapshot(region)), region_id: region });
}

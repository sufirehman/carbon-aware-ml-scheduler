import { loadPrices } from "@/lib/server/prices";
import { parseRegion } from "@/lib/regions";

/** GET /api/prices?region=1..14: Octopus Agile unit rates (cached 30 min). Prices are regional. */
export async function GET(request: Request) {
  const region = parseRegion(new URL(request.url).searchParams.get("region"));
  if (region == null) return Response.json({ error: "Prices are regional: give region=1..14" }, { status: 422 });
  const prices = await loadPrices(region);
  return prices ? Response.json(prices) : Response.json({ error: "Octopus prices unavailable" }, { status: 503 });
}

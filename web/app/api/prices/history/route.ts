import { loadPriceHistory } from "@/lib/server/prices";
import { parseRegion } from "@/lib/regions";

/** GET /api/prices/history?region=1..14: the last 31 days of actual Agile unit rates (cached 6h). */
export async function GET(request: Request) {
  const region = parseRegion(new URL(request.url).searchParams.get("region"));
  if (region == null) return Response.json({ error: "Prices are regional: give region=1..14" }, { status: 422 });
  const history = await loadPriceHistory(region);
  return history ? Response.json(history) : Response.json({ error: "Octopus price history unavailable" }, { status: 503 });
}

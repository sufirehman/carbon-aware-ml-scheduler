import { loadHeatmap } from "@/lib/server/heatmap";
import { parseRegion } from "@/lib/regions";

/** GET /api/heatmap[?region=1..14]: median intensity by weekday x hour over 8 weeks (cached 1h). */
export async function GET(request: Request) {
  const hm = await loadHeatmap(parseRegion(new URL(request.url).searchParams.get("region")));
  return hm ? Response.json(hm) : Response.json({ error: "History unavailable" }, { status: 503 });
}

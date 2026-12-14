import { loadHardware } from "@/lib/server/hardware";

/** GET /api/hardware: the hardware library from the database (cached an hour). */
export async function GET() {
  const hw = await loadHardware();
  return hw ? Response.json(hw) : Response.json({ error: "Hardware library unavailable" }, { status: 503 });
}

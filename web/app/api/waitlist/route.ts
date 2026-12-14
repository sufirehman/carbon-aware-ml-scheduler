import { clientIp, ipHash, saveSignup } from "@/lib/server/waitlist";
import { HONEYPOT, validateSignup } from "@/lib/waitlist";

/**
 * POST /api/waitlist: a beta sign-up (JSON: email, gpus, tariff, monthlyBill, wouldPay, consent).
 * 200 saved (or a honeypot hit, answered the same so bots learn nothing) | 400 invalid, with the
 * field | 429 too many sign-ups from this address in the last hour | 503 not configured / database down
 */
export async function POST(request: Request) {
  const body = (await request.json().catch(() => null)) as Record<string, unknown> | null;
  if (!body || typeof body !== "object") return Response.json({ error: "Send the form as JSON." }, { status: 400 });
  if (typeof body[HONEYPOT] === "string" && body[HONEYPOT].trim() !== "") return Response.json({ ok: true });

  const checked = validateSignup(body);
  if (!checked.ok) return Response.json({ error: checked.error, field: checked.field }, { status: 400 });

  const url = process.env.DATABASE_URL;
  if (!url) return Response.json({ error: "Sign-ups are not available right now." }, { status: 503 });
  try {
    const result = await saveSignup(url, checked.signup, ipHash(clientIp(request)));
    if (result === "rate_limited")
      return Response.json({ error: "Too many sign-ups from your connection. Please try again in an hour." }, { status: 429 });
    return Response.json({ ok: true });
  } catch (e) {
    console.error(`waitlist: save failed (${e instanceof Error ? e.name : "error"})`);
    return Response.json({ error: "Something went wrong saving your sign-up. Please try again in a few minutes." }, { status: 503 });
  }
}

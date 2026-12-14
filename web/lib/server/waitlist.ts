import "server-only";

import { createHmac } from "node:crypto";
import type { Signup, SignupRow } from "@/lib/waitlist";
import { RATE_LIMIT_PER_HOUR } from "@/lib/waitlist";
import { sqlFor, UTC } from "./db";

/**
 * Waitlist storage in Neon (table `waitlist`, migration 0006). The IP address is never stored:
 * only an HMAC-SHA256 of it keyed with WAITLIST_IP_SALT, used to count sign-ups per hour.
 */

/** The first address in x-forwarded-for (Vercel sets it), or null. */
export function clientIp(request: Request): string | null {
  const fwd = request.headers.get("x-forwarded-for")?.split(",")[0]?.trim();
  return fwd || request.headers.get("x-real-ip") || null;
}

/** Keyed hash of the IP. Without WAITLIST_IP_SALT it falls back to another server-only secret. */
export function ipHash(ip: string | null): string | null {
  if (!ip) return null;
  const key = process.env.WAITLIST_IP_SALT || process.env.DATABASE_URL;
  if (!key) return null;
  if (!process.env.WAITLIST_IP_SALT) console.warn("waitlist: WAITLIST_IP_SALT is not set; using a fallback key");
  return createHmac("sha256", key).update(ip).digest("hex");
}

export type SaveResult = "saved" | "rate_limited";

export async function saveSignup(databaseUrl: string, s: Signup, hash: string | null): Promise<SaveResult> {
  const sql = sqlFor(databaseUrl);
  if (hash) {
    const rows = (await sql.query(
      `SELECT count(*)::int AS n FROM waitlist WHERE ip_hash = $1 AND updated_at > now() - interval '1 hour'`,
      [hash],
    )) as unknown as { n: number }[];
    if ((rows[0]?.n ?? 0) >= RATE_LIMIT_PER_HOUR) return "rate_limited";
  }
  await sql.query(
    `INSERT INTO waitlist (email, gpus, tariff, monthly_bill, would_pay, consent_at, ip_hash)
     VALUES ($1, $2, $3, $4, $5, now(), $6)
     ON CONFLICT (email) DO UPDATE SET gpus = EXCLUDED.gpus, tariff = EXCLUDED.tariff,
       monthly_bill = EXCLUDED.monthly_bill, would_pay = EXCLUDED.would_pay,
       consent_at = EXCLUDED.consent_at, ip_hash = EXCLUDED.ip_hash, updated_at = now()`,
    [s.email, s.gpus, s.tariff, s.monthlyBill, s.wouldPay, hash],
  );
  return "saved";
}

export async function listSignups(databaseUrl: string): Promise<SignupRow[]> {
  return (await sqlFor(databaseUrl).query(
    `SELECT ${UTC("created_at")} AS created_at, ${UTC("updated_at")} AS updated_at, email, gpus, tariff,
            monthly_bill, would_pay, ${UTC("consent_at")} AS consent_at
     FROM waitlist ORDER BY created_at`,
  )) as unknown as SignupRow[];
}

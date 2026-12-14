/** POST /api/waitlist and GET /api/waitlist/export, with the database layer faked. */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

vi.mock("server-only", () => ({}));
const db = vi.hoisted(() => ({ saveSignup: vi.fn(), listSignups: vi.fn() }));
vi.mock("@/lib/server/waitlist", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/lib/server/waitlist")>()),
  saveSignup: db.saveSignup,
  listSignups: db.listSignups,
}));

import { POST } from "./route";
import { GET } from "./export/route";

const body = { email: "a@b.co", gpus: "1 x 4090", tariff: "agile", monthlyBill: "£30", wouldPay: "yes", consent: true };
const post = (b: unknown, ip = "203.0.113.7") =>
  POST(new Request("http://x/api/waitlist", { method: "POST", body: JSON.stringify(b), headers: { "x-forwarded-for": `${ip}, 10.0.0.1` } }));

beforeEach(() => {
  vi.stubEnv("DATABASE_URL", "postgresql://u:p@host/db");
  vi.stubEnv("WAITLIST_IP_SALT", "salt-for-tests");
  vi.stubEnv("WAITLIST_EXPORT_TOKEN", "export-token-0123456789");
  db.saveSignup.mockResolvedValue("saved");
  db.listSignups.mockResolvedValue([]);
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.clearAllMocks();
});

describe("POST /api/waitlist", () => {
  it("saves a valid sign-up with a hashed IP, never the IP itself", async () => {
    const res = await post(body);
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ ok: true });
    const [, signup, hash] = db.saveSignup.mock.calls[0];
    expect(signup.email).toBe("a@b.co");
    expect(hash).toMatch(/^[0-9a-f]{64}$/);
    expect(JSON.stringify(db.saveSignup.mock.calls[0])).not.toContain("203.0.113.7");
  });

  it("hashes the same IP the same way, and different IPs differently", async () => {
    await post(body);
    await post(body);
    await post(body, "198.51.100.1");
    const hashes = db.saveSignup.mock.calls.map((c) => c[2]);
    expect(hashes[0]).toBe(hashes[1]);
    expect(hashes[2]).not.toBe(hashes[0]);
  });

  it("answers a honeypot hit like a success and stores nothing", async () => {
    const res = await post({ ...body, company: "Spam Ltd" });
    expect(res.status).toBe(200);
    expect(db.saveSignup).not.toHaveBeenCalled();
  });

  it("names the invalid field", async () => {
    const res = await post({ ...body, consent: false });
    expect(res.status).toBe(400);
    expect((await res.json()).field).toBe("consent");
    expect(db.saveSignup).not.toHaveBeenCalled();
  });

  it("rejects a body that is not JSON", async () => {
    const res = await POST(new Request("http://x/api/waitlist", { method: "POST", body: "email=a@b.co" }));
    expect(res.status).toBe(400);
  });

  it("returns 429 when rate-limited", async () => {
    db.saveSignup.mockResolvedValue("rate_limited");
    expect((await post(body)).status).toBe(429);
  });

  it("returns 503 without a database, or when it fails", async () => {
    db.saveSignup.mockRejectedValue(new Error("connection refused"));
    expect((await post(body)).status).toBe(503);
    vi.stubEnv("DATABASE_URL", "");
    expect((await post(body)).status).toBe(503);
  });
});

describe("GET /api/waitlist/export", () => {
  const get = (auth?: string) => GET(new Request("http://x/api/waitlist/export", { headers: auth ? { authorization: auth } : {} }));

  it("refuses without the right token", async () => {
    expect((await get()).status).toBe(401);
    expect((await get("Bearer wrong")).status).toBe(401);
    expect((await get("export-token-0123456789")).status).toBe(401);
    expect(db.listSignups).not.toHaveBeenCalled();
  });

  it("refuses everything when the token is not configured or too short", async () => {
    vi.stubEnv("WAITLIST_EXPORT_TOKEN", "");
    expect((await get("Bearer ")).status).toBe(503);
    vi.stubEnv("WAITLIST_EXPORT_TOKEN", "short");
    expect((await get("Bearer short")).status).toBe(503);
  });

  it("returns CSV, never cached, with the right token", async () => {
    db.listSignups.mockResolvedValue([
      { created_at: "t", updated_at: "t", email: "a@b.co", gpus: "=cmd", tariff: "agile", monthly_bill: "£1", would_pay: "yes", consent_at: "t" },
    ]);
    const res = await get("Bearer export-token-0123456789");
    expect(res.status).toBe(200);
    expect(res.headers.get("content-type")).toContain("text/csv");
    expect(res.headers.get("cache-control")).toBe("no-store");
    const csv = await res.text();
    expect(csv).toContain('"a@b.co"');
    expect(csv).toContain(`"'=cmd"`);
  });
});

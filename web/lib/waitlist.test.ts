import { describe, expect, it } from "vitest";
import { csvCell, toCsv, validateSignup, type SignupRow } from "./waitlist";

const good = {
  email: "  Someone@Example.COM ",
  gpus: "2 x RTX 4090",
  tariff: "agile",
  monthlyBill: "about £40",
  wouldPay: "maybe",
  consent: true,
};

describe("validateSignup", () => {
  it("cleans a good sign-up: email lower-cased, whitespace collapsed", () => {
    const r = validateSignup({ ...good, gpus: "  2 x\n RTX   4090 " });
    expect(r).toEqual({
      ok: true,
      signup: { email: "someone@example.com", gpus: "2 x RTX 4090", tariff: "agile", monthlyBill: "about £40", wouldPay: "maybe" },
    });
  });

  it.each([
    [{ email: "not-an-email" }, "email"],
    [{ email: `${"a".repeat(250)}@x.co` }, "email"],
    [{ gpus: "   " }, "gpus"],
    [{ gpus: "x".repeat(201) }, "gpus"],
    [{ tariff: "economy7" }, "tariff"],
    [{ monthlyBill: "" }, "monthlyBill"],
    [{ wouldPay: "definitely" }, "wouldPay"],
    [{ consent: "true" }, "consent"],
    [{ consent: false }, "consent"],
  ])("rejects %o (field %s)", (patch, field) => {
    const r = validateSignup({ ...good, ...patch });
    expect(r.ok).toBe(false);
    if (!r.ok) expect(r.field).toBe(field);
  });

  it("ignores non-string answers", () => {
    expect(validateSignup({ ...good, gpus: { $gt: "" } }).ok).toBe(false);
  });
});

describe("CSV export", () => {
  it("quotes every cell and doubles quotes", () => {
    expect(csvCell('say "hi", ok')).toBe('"say ""hi"", ok"');
  });

  it("stops spreadsheet formulas", () => {
    expect(csvCell("=HYPERLINK(\"x\")")).toBe('"\'=HYPERLINK(""x"")"');
    for (const c of ["+", "-", "@", "\t"]) expect(csvCell(`${c}1`)).toBe(`"'${c}1"`);
    expect(csvCell("4090 = hot")).toBe('"4090 = hot"');
  });

  it("writes a header and one line per sign-up", () => {
    const row: SignupRow = {
      created_at: "2026-12-14T10:00:00Z",
      updated_at: "2026-12-14T10:00:00Z",
      email: "a@b.co",
      gpus: "1 x 3090",
      tariff: "fixed",
      monthly_bill: "£20",
      would_pay: "no",
      consent_at: "2026-12-14T10:00:00Z",
    };
    const lines = toCsv([row]).trimEnd().split("\r\n");
    expect(lines[0]).toBe("created_at,updated_at,email,gpus,tariff,monthly_bill,would_pay,consent_at");
    expect(lines[1]).toContain('"a@b.co","1 x 3090","fixed"');
    expect(lines).toHaveLength(2);
  });
});

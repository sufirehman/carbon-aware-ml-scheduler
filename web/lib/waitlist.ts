/**
 * Beta waitlist: the four questions from the spec, validation and the CSV export format.
 * Shared by the form (client) and the API route (server); no I/O here.
 */

export const QUESTIONS = {
  gpus: "Which GPUs do you run, and how many?",
  tariff: "What electricity tariff are you on?",
  monthlyBill: "Roughly what do your GPUs add to your monthly power bill?",
  wouldPay: "Would you pay £6 a month per machine if it saved you at least £18?",
} as const;

export const TARIFFS = [
  { value: "agile", label: "Octopus Agile" },
  { value: "other_tou", label: "Other time-of-use" },
  { value: "fixed", label: "Fixed" },
  { value: "not_sure", label: "Not sure" },
] as const;

export const WOULD_PAY = [
  { value: "yes", label: "Yes" },
  { value: "maybe", label: "Maybe" },
  { value: "no", label: "No" },
] as const;

export type TariffAnswer = (typeof TARIFFS)[number]["value"];
export type WouldPay = (typeof WOULD_PAY)[number]["value"];

export type Signup = {
  email: string;
  gpus: string;
  tariff: TariffAnswer;
  monthlyBill: string;
  wouldPay: WouldPay;
};

/** The hidden honeypot field: people never see it, bots that fill every input do. */
export const HONEYPOT = "company";

/** Sign-ups allowed per IP address per hour. */
export const RATE_LIMIT_PER_HOUR = 5;

export const MAX_TEXT = 200;
const EMAIL = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;

export type Invalid = { field: keyof Signup | "consent"; error: string };

const text = (v: unknown) => (typeof v === "string" ? v.trim().replace(/\s+/g, " ") : "");

/** Check a submitted body. Returns the cleaned sign-up, or the first problem. */
export function validateSignup(body: Record<string, unknown>): { ok: true; signup: Signup } | ({ ok: false } & Invalid) {
  const email = text(body.email).toLowerCase();
  if (!EMAIL.test(email) || email.length > 254) return { ok: false, field: "email", error: "Enter a valid email address." };
  const gpus = text(body.gpus);
  if (!gpus) return { ok: false, field: "gpus", error: "Tell us which GPUs you run, and how many." };
  if (gpus.length > MAX_TEXT) return { ok: false, field: "gpus", error: `Keep it under ${MAX_TEXT} characters.` };
  const tariff = TARIFFS.find((t) => t.value === body.tariff)?.value;
  if (!tariff) return { ok: false, field: "tariff", error: "Pick your electricity tariff (or Not sure)." };
  const monthlyBill = text(body.monthlyBill);
  if (!monthlyBill) return { ok: false, field: "monthlyBill", error: "A rough guess is fine, or write \"don't know\"." };
  if (monthlyBill.length > MAX_TEXT) return { ok: false, field: "monthlyBill", error: `Keep it under ${MAX_TEXT} characters.` };
  const wouldPay = WOULD_PAY.find((w) => w.value === body.wouldPay)?.value;
  if (!wouldPay) return { ok: false, field: "wouldPay", error: "Pick Yes, Maybe or No." };
  if (body.consent !== true) return { ok: false, field: "consent", error: "Tick the box to agree to us storing your answers." };
  return { ok: true, signup: { email, gpus, tariff, monthlyBill, wouldPay } };
}

export type SignupRow = {
  created_at: string;
  updated_at: string;
  email: string;
  gpus: string;
  tariff: string;
  monthly_bill: string;
  would_pay: string;
  consent_at: string;
};

export const CSV_COLUMNS: (keyof SignupRow)[] = ["created_at", "updated_at", "email", "gpus", "tariff", "monthly_bill", "would_pay", "consent_at"];

/**
 * One CSV cell: always quoted, quotes doubled, and a leading = + - @ (or tab/CR) prefixed with '
 * so a spreadsheet never runs an answer as a formula.
 */
export function csvCell(v: string): string {
  const safe = /^[=+\-@\t\r]/.test(v) ? `'${v}` : v;
  return `"${safe.replace(/"/g, '""')}"`;
}

export function toCsv(rows: SignupRow[]): string {
  const lines = [CSV_COLUMNS.join(","), ...rows.map((r) => CSV_COLUMNS.map((c) => csvCell(String(r[c] ?? ""))).join(","))];
  return lines.join("\r\n") + "\r\n";
}

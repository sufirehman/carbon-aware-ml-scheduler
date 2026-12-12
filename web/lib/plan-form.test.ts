import { describe, expect, it } from "vitest";
import { errorText, FORM_DEFAULTS, formFromQuery, queryFromForm, requestFromForm, snippetFromForm, type PlanForm } from "./plan-form";

const JOB: PlanForm = {
  ...FORM_DEFAULTS,
  name: "llama-ft-08",
  count: 4,
  hours: 14,
  deadline: "2026-12-13T09:00:00.000Z",
  region: 12,
  overhead: 10,
};

describe("plan form <-> URL", () => {
  it("round-trips through the query string", () => {
    expect(formFromQuery(queryFromForm(JOB))).toEqual(JOB);
    const withPostcode = { ...JOB, region: null, postcode: "SW1A", watts: 300, objective: "cost" as const, pause: false };
    expect(formFromQuery(queryFromForm(withPostcode))).toEqual(withPostcode);
  });

  it("keeps shared links short: defaults are left out", () => {
    expect(queryFromForm(FORM_DEFAULTS).toString()).toBe("hours=4");
    expect(queryFromForm(JOB).toString()).toBe("name=llama-ft-08&count=4&hours=14&deadline=2026-12-13T09%3A00Z&region=12&overhead=10");
  });

  it("ignores junk and out-of-range values", () => {
    const f = formFromQuery(new URLSearchParams("hours=-3&count=abc&region=99&gpu=<script>&deadline=soon&objective=fast"));
    expect(f).toEqual(FORM_DEFAULTS);
  });

  it("a postcode wins over a region", () => {
    const f = formFromQuery(new URLSearchParams("region=3&postcode=rg10"));
    expect([f.region, f.postcode]).toEqual([null, "RG10"]);
  });
});

describe("request and snippet", () => {
  it("builds the POST /plan body", () => {
    expect(requestFromForm(JOB)).toMatchObject({
      name: "llama-ft-08",
      gpu: "a100",
      gpu_count: 4,
      watts_per_gpu: null,
      compute_hours: 14,
      deadline: "2026-12-13T09:00:00.000Z",
      interruptible: true,
      resume_overhead_min: 10,
      region: 12,
      postcode: null,
      objective: "carbon",
    });
  });

  it("writes the same plan as Python", () => {
    const code = snippetFromForm(JOB);
    expect(code).toContain("camltc.plan_job(");
    expect(code).toContain('    deadline="2026-12-13T09:00Z",');
    expect(code).toContain("    interruptible=True,");
    expect(code).toContain("    resume_overhead_min=10,");
    expect(code).toContain("    region_id=12,");
    expect(code).not.toContain("objective=");
  });

  it("explains FastAPI errors in one line", () => {
    expect(errorText("too long")).toBe("too long");
    expect(errorText([{ loc: ["body", "compute_hours"], msg: "must be > 0" }])).toBe("compute_hours: must be > 0");
  });
});

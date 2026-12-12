/**
 * Typed client for the FastAPI backend. Types are generated from FastAPI's OpenAPI schema:
 *   python -m api.export_openapi && npm run gen:api
 */
import type { components } from "./api-types";

export type GridResponse = components["schemas"]["GridResponse"];
export type Slot = components["schemas"]["Slot"];
export type CleanWindow = components["schemas"]["CleanWindow"];
export type PlanRequest = components["schemas"]["PlanRequest"];
export type PlanResponse = components["schemas"]["PlanResponse"];
export type Health = components["schemas"]["Health"];
export type ErrorBand = components["schemas"]["ErrorBand"];
export type HeatmapResponse = components["schemas"]["HeatmapResponse"];
export type PricesResponse = components["schemas"]["PricesResponse"];
export type PriceSlot = components["schemas"]["PriceSlot"];
export type HardwareResponse = components["schemas"]["HardwareResponse"];
export type HardwareItem = components["schemas"]["HardwareItem"];
export type PlanOption = components["schemas"]["PlanOption"];
export type PlanSlot = components["schemas"]["PlanSlot"];

/**
 * The FastAPI backend (Render). Unset in production means "not connected yet": callers show that,
 * rather than silently calling localhost from a visitor's browser.
 */
export const API_URL: string | null =
  process.env.NEXT_PUBLIC_API_URL || (process.env.NODE_ENV === "production" ? null : "http://localhost:8000");

export class ApiError extends Error {
  constructor(
    public status: number,
    public detail: unknown,
  ) {
    super(typeof detail === "string" ? detail : `API error ${status}`);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  if (!API_URL) throw new ApiError(0, "The planner API is not connected yet (NEXT_PUBLIC_API_URL is not set).");
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  const body = await res.json().catch(() => null);
  if (!res.ok) throw new ApiError(res.status, body?.detail ?? body);
  return body as T;
}

export const api = {
  health: () => request<Health>("/health"),
  grid: (params: { region?: number; postcode?: string } = {}) => {
    const q = new URLSearchParams();
    if (params.region) q.set("region", String(params.region));
    if (params.postcode) q.set("postcode", params.postcode);
    const qs = q.toString();
    return request<GridResponse>(`/grid${qs ? `?${qs}` : ""}`);
  },
  plan: (body: PlanRequest) => request<PlanResponse>("/plan", { method: "POST", body: JSON.stringify(body) }),
  hardware: () => request<HardwareResponse>("/hardware"),
};

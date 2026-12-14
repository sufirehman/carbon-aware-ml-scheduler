export const APP_NAV = [
  { href: "/home", label: "Home" },
  { href: "/plan", label: "Plan a job" },
  { href: "/jobs", label: "Jobs" },
  { href: "/grid", label: "Grid" },
  { href: "/ledger", label: "Ledger & reports" },
  { href: "/lab", label: "Lab" },
  { href: "/settings", label: "Settings" },
] as const;

export const MARKETING_NAV = [
  { href: "/", label: "Home" },
  { href: "/calculator", label: "Calculator" },
  { href: "/beta", label: "Join beta" },
] as const;

/** The earlier carbon tools, kept and reachable from the Tools menu. */
export const TOOLS_NAV = [
  { href: "/grid", label: "Grid", hint: "UK grid carbon and Agile prices, 48h" },
  { href: "/plan", label: "Plan a job", hint: "Cleanest or cheapest plan before a deadline" },
] as const;

export const FOOTER_NAV = [
  { href: "/docs", label: "Docs", note: "being updated for the new product" },
  { href: "/privacy", label: "Privacy" },
  { href: "https://github.com/sufirehman/carbon-aware-ml-scheduler", label: "GitHub" },
] as const;

import "server-only";

import { neon } from "@neondatabase/serverless";

/**
 * The Neon HTTP driver, with Next's fetch cache kept out of it: the driver talks HTTP via fetch,
 * and those responses would otherwise be cached underneath our own "use cache" lifetimes
 * (see snapshot.test.ts, which guards this).
 */
export function sqlFor(url: string) {
  return neon(url, { fetchOptions: { cache: "no-store" } });
}

export const UTC = (col: string) => `to_char(${col} AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS"Z"')`;

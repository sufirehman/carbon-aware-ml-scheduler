import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  /* config options here */
  cacheComponents: true,
  partialPrefetching: true,
  async redirects() {
    // The v1 pricing page described a different product; until v2 pricing is set, send people to the beta.
    // Phase V: the old app's placeholder pages (routes kept for later phases) also go to the beta.
    const toBeta = ["/pricing", "/home", "/jobs", "/jobs/:id", "/ledger", "/lab", "/settings"];
    return toBeta.map((source) => ({ source, destination: "/beta", permanent: false }));
  },
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;

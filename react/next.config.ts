import type { NextConfig } from "next";

/**
 * Headers every response carries. The console is an operator tool served
 * behind a gate: nothing may frame it, nothing may sniff a type it did not
 * declare, and a referrer never leaves the origin. The content policy admits
 * only what the console itself serves; the inline allowances are what
 * Next.js and Tailwind need for their own scripts and styles.
 */
const SECURITY_HEADERS = [
  { key: "X-Frame-Options", value: "DENY" },
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "same-origin" },
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=()" },
  {
    key: "Content-Security-Policy",
    value: [
      "default-src 'self'",
      "script-src 'self' 'unsafe-inline' 'unsafe-eval'",
      "style-src 'self' 'unsafe-inline'",
      "img-src 'self' data: blob:",
      "font-src 'self' data:",
      "connect-src 'self'",
      "frame-ancestors 'none'",
      "base-uri 'self'",
      "form-action 'self'",
    ].join("; "),
  },
];

const nextConfig: NextConfig = {
  output: "standalone",
  // Memoises components and hooks at build time, so a parent's render does
  // not cascade through children whose props did not change.
  reactCompiler: true,
  // Kept out of the bundle: native modules (DuckDB, the Snowflake driver) and
  // packages that load files at run time.
  serverExternalPackages: [
    "snowflake-sdk",
    "@kubernetes/client-node",
    "hyparquet",
    "postgres",
    "@duckdb/node-api",
    "@duckdb/node-bindings",
  ],
  // Data SQL runs DuckDB in a process of its own, started from a script the
  // server does not import, so file tracing follows neither: the script and
  // DuckDB's packages - its binding loads a shared library beside it - are
  // copied whole.
  outputFileTracingIncludes: {
    "/**": [
      "./src/server/ask/data-sql-worker.mjs",
      "./node_modules/@duckdb/node-api/**",
      "./node_modules/@duckdb/node-bindings/**",
      "./node_modules/@duckdb/node-bindings-*/**",
    ],
  },
  async headers() {
    return [{ source: "/(.*)", headers: SECURITY_HEADERS }];
  },
};

export default nextConfig;

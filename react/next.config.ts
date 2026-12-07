import { readdirSync } from "node:fs";
import type { NextConfig } from "next";

/**
 * Whether this Linux host uses musl rather than glibc. The server runs on the
 * libc it is built on (the image's build stage and runtime are both Debian;
 * App Runtime builds where it runs), and the package manager installs native
 * packages for both, so the other libc's binaries are dead weight: about 80 MB
 * of DuckDB and libvips per image. Checked as detect-libc does: Node's report
 * names a glibc runtime, else a musl loader is present.
 */
function hostIsMusl(): boolean {
  if (process.platform !== "linux") return false;
  const report = process.report?.getReport() as { header?: { glibcVersionRuntime?: string } } | undefined;
  if (report?.header?.glibcVersionRuntime) return false;
  try {
    return readdirSync("/lib").some((name) => name.startsWith("ld-musl-"));
  } catch {
    return false;
  }
}
const musl = hostIsMusl();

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
  // CI runs `bun run typecheck` as a step of its own and sets this for the
  // build after it, which would otherwise check the same code again. Every
  // other build, the images' included, still fails on a type error.
  typescript: { ignoreBuildErrors: process.env.FLAKEGRAPH_BUILD_TYPECHECKED === "1" },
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
  // copied whole, the binding only for this platform and libc.
  outputFileTracingIncludes: {
    "/**": [
      "./src/server/ask/data-sql-worker.mjs",
      "./node_modules/@duckdb/node-api/**",
      "./node_modules/@duckdb/node-bindings/**",
      `./node_modules/@duckdb/node-bindings-${process.platform}-${process.arch}${musl ? "-musl" : ""}/**`,
    ],
  },
  outputFileTracingExcludes: {
    // Next's own server trace, which is where sharp (its image optimizer)
    // comes in: the trace takes both libcs' builds.
    "next-server": [musl ? "**/@img/sharp-*linux-*/**" : "**/@img/sharp-*linuxmusl-*/**"],
    "/**": [
      // Server code is bundled, yet the trace still copies sources, tests and
      // fixtures from beside the files the server reads at run time.
      "./src/**/*.{ts,tsx,json}",
      "./src/**/__fixtures__/**",
      "./{components,tsconfig}.json",
    ],
  },
  async headers() {
    return [{ source: "/(.*)", headers: SECURITY_HEADERS }];
  },
};

export default nextConfig;

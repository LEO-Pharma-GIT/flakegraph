import { existsSync, readdirSync, readFileSync } from "node:fs";
import path from "node:path";
import ts from "typescript";
import { describe, expect, it } from "vitest";

// What the browser loads up front is what client components import statically.
// Two server modules must stay out of it: the Effect schemas (Effect is about a
// quarter of a megabyte) and anything importing node:* (bundled as a polyfill).
// Lazy imports (import("...")) are split off and not followed.

const SRC = path.resolve(__dirname, "..");

/** The modules a file imports or re-exports for values; type-only imports are erased. */
function valueImports(file: string): string[] {
  const source = ts.createSourceFile(file, readFileSync(file, "utf8"), ts.ScriptTarget.Latest);
  return source.statements.flatMap((statement) => {
    if (ts.isImportDeclaration(statement)) {
      const clause = statement.importClause;
      const bindings = clause?.namedBindings;
      const typeOnly = clause?.isTypeOnly || (clause && !clause.name && bindings && ts.isNamedImports(bindings) &&
        bindings.elements.length > 0 && bindings.elements.every((element) => element.isTypeOnly));
      return typeOnly ? [] : [(statement.moduleSpecifier as ts.StringLiteral).text];
    }
    if (ts.isExportDeclaration(statement) && statement.moduleSpecifier && !statement.isTypeOnly) {
      return [(statement.moduleSpecifier as ts.StringLiteral).text];
    }
    return [];
  });
}

function resolveSource(from: string, specifier: string): string | null {
  const base = specifier.startsWith("@/")
    ? path.join(SRC, specifier.slice(2))
    : specifier.startsWith(".")
      ? path.resolve(path.dirname(from), specifier)
      : null;
  if (!base) return null;
  return [base, `${base}.ts`, `${base}.tsx`, path.join(base, "index.ts")].find(
    (candidate) => existsSync(candidate) && !candidate.endsWith(path.sep) && /\.tsx?$/.test(candidate),
  ) ?? null;
}

function clientEntries(dir: string): string[] {
  return readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) return clientEntries(full);
    return /\.tsx?$/.test(entry.name) && !/\.test\.tsx?$/.test(entry.name) &&
      readFileSync(full, "utf8").startsWith('"use client"')
      ? [full]
      : [];
  });
}

/** Every source file the client entries reach through static value imports, with the package imports of each. */
function clientGraph(): Map<string, string[]> {
  const seen = new Map<string, string[]>();
  const queue = clientEntries(SRC);
  while (queue.length) {
    const file = queue.pop()!;
    if (seen.has(file)) continue;
    const specifiers = valueImports(file);
    seen.set(file, specifiers.filter((specifier) => !resolveSource(file, specifier) && !specifier.startsWith(".")));
    for (const specifier of specifiers) {
      const next = resolveSource(file, specifier);
      if (next) queue.push(next);
    }
  }
  return seen;
}

describe("the client bundle", () => {
  const graph = clientGraph();
  const relative = (file: string) => path.relative(SRC, file);

  it("starts from the console's client components", () => {
    expect([...graph.keys()].map(relative)).toContain(path.join("components", "console", "console-app.tsx"));
  });

  it("takes only types from the Effect schemas", () => {
    expect([...graph.keys()].map(relative)).not.toContain(path.join("server", "protocol", "schema.ts"));
    const effect = [...graph].filter(([, packages]) => packages.some((name) => name === "effect" || name.startsWith("effect/")));
    expect(effect.map(([file]) => relative(file))).toEqual([]);
  });

  it("imports no Node built-ins", () => {
    const node = [...graph].filter(([, packages]) => packages.some((name) => name.startsWith("node:")));
    expect(node.map(([file]) => relative(file))).toEqual([]);
  });

  it("keeps the protocol constants identical to what the schema module exports", async () => {
    const [schema, constants] = await Promise.all([import("@/server/protocol/schema"), import("@/server/protocol/constants")]);
    for (const [name, value] of Object.entries(constants)) {
      expect(schema[name as keyof typeof schema], name).toBe(value);
    }
  });
});

/**
 * The sandbox a data SQL query runs in: a process of its own, holding one
 * in-memory DuckDB, so that a query that takes more memory or time than it
 * may is ended by ending this process, never the console's (data-sql.ts
 * watches it and kills it).
 *
 * The database is created shut off from files, the network and extensions,
 * with its configuration locked; it is filled only through the appender with
 * the values the console sends. Messages, one at a time:
 *   { op: "parse", query }          -> { tree } | { error }
 *   { op: "table", name, columns }  -> { ok }   | { error }
 *   { op: "run", query, ... }       -> { columns, rows } | { error }
 */

import { writeFileSync } from "node:fs";
import { DuckDBInstance } from "@duckdb/node-api";

// On Linux, the first process the kernel ends when memory runs out.
try {
  writeFileSync("/proc/self/oom_score_adj", "1000");
} catch {
  // Not Linux, or not allowed: the console's watch still ends it.
}

const settings = JSON.parse(process.env.FLAKEGRAPH_SQL_SANDBOX ?? "{}");
const instance = await DuckDBInstance.create(":memory:", {
  threads: String(settings.threads ?? 2),
  memory_limit: String(settings.memoryLimit ?? "512MB"),
  enable_external_access: "false",
  autoload_known_extensions: "false",
  autoinstall_known_extensions: "false",
  lock_configuration: "true",
});
const connection = await instance.connect();

const quote = (identifier) => `"${String(identifier).replace(/"/g, '""')}"`;
const firstLine = (error) => (error instanceof Error ? error.message : String(error)).split("\n")[0];

async function parse({ query }) {
  const reader = await connection.runAndReadAll("SELECT json_serialize_sql($1::VARCHAR) AS tree", [query]);
  return { tree: String(reader.getRowObjects()[0]?.tree ?? "{}") };
}

/** A table of the columns sent, each typed as sent; a date as a timestamp. */
async function table({ name, columns }) {
  const staging = `__loading_${name}`;
  const definitions = columns.map((column) => `${quote(column.name)} ${column.type === "DOUBLE" ? "DOUBLE" : "VARCHAR"}`);
  await connection.run(`CREATE TABLE ${quote(staging)} (${definitions.join(", ")})`);
  const appender = await connection.createAppender(staging);
  const rows = columns[0]?.values.length ?? 0;
  for (let row = 0; row < rows; row += 1) {
    for (const column of columns) {
      const value = column.values[row];
      if (value === null || value === undefined) appender.appendNull();
      else if (column.type === "DOUBLE") appender.appendDouble(value);
      else appender.appendVarchar(value);
    }
    appender.endRow();
  }
  appender.closeSync();
  const selects = columns.map((column) =>
    column.type === "TIMESTAMP" ? `TRY_CAST(${quote(column.name)} AS TIMESTAMP) AS ${quote(column.name)}` : quote(column.name),
  );
  await connection.run(`CREATE TABLE ${quote(name)} AS SELECT ${selects.join(", ")} FROM ${quote(staging)}`);
  await connection.run(`DROP TABLE ${quote(staging)}`);
  return { ok: true };
}

async function run({ query, maxRows, timeLimitMs, cellLength }) {
  const timer = setTimeout(() => connection.interrupt(), timeLimitMs);
  try {
    // On lines of their own, so a comment closing the query closes only it.
    const reader = await connection.runAndReadAll(`SELECT * FROM (\n${query}\n) AS answer LIMIT ${maxRows + 1}`);
    const names = reader.columnNames();
    const rows = reader.getRowsJson().map((row) =>
      row.map((value) => {
        if (value === null || typeof value === "number" || typeof value === "boolean") return value;
        const text = typeof value === "string" ? value : JSON.stringify(value);
        return text.length > cellLength ? `${text.slice(0, cellLength)}...` : text;
      }),
    );
    return { columns: names, rows };
  } finally {
    clearTimeout(timer);
  }
}

const handlers = { parse, table, run };

process.on("message", async (message) => {
  try {
    const handler = handlers[message?.op];
    if (!handler) throw new Error(`Unknown operation ${message?.op}`);
    process.send({ id: message.id, ...(await handler(message)) });
  } catch (error) {
    process.send({ id: message?.id, error: firstLine(error) });
  }
});
process.on("disconnect", () => process.exit(0));
process.send({ ready: true });

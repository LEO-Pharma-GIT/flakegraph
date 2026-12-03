/**
 * The sandbox a data SQL query runs in: a process of its own, holding one
 * in-memory DuckDB, so that a query that takes more memory or time than it
 * may is ended by ending this process, never the console's (data-sql.ts
 * watches it and kills it).
 *
 * The database is created shut off from files, the network and extensions,
 * with its configuration locked; it is filled only through the appender with
 * the values the console sends. Messages, one at a time:
 *   { op: "parse", query }             -> { tree } | { error }
 *   { op: "create", name, columns }    -> { ok }   (columns: name and type)
 *   { op: "rows", name, values }       -> { ok }   (one array per column, a run of rows)
 *   { op: "finish", name }             -> { ok }
 *   { op: "run", query, ... }          -> { columns, columnCount, rows } | { error }
 * Rows arrive a run at a time and go straight into DuckDB, so this process
 * never holds more of a table's values than one run.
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
  // Nothing spilled to disk: past its memory a query fails instead. Set
  // before file access is shut off, which then refuses to change it.
  temp_directory: "",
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

const loading = new Map();

/** A table of the columns announced, filled by the runs of rows that follow. */
async function create({ name, columns }) {
  const staging = `__loading_${name}`;
  const definitions = columns.map((column) => `${quote(column.name)} ${column.type === "DOUBLE" ? "DOUBLE" : "VARCHAR"}`);
  await connection.run(`CREATE TABLE ${quote(staging)} (${definitions.join(", ")})`);
  loading.set(name, { staging, columns, appender: await connection.createAppender(staging) });
  return { ok: true };
}

function rows({ name, values }) {
  const { columns, appender } = loading.get(name);
  const count = values[0]?.length ?? 0;
  for (let row = 0; row < count; row += 1) {
    for (let index = 0; index < columns.length; index += 1) {
      const value = values[index][row];
      if (value === null || value === undefined) appender.appendNull();
      else if (columns[index].type === "DOUBLE") appender.appendDouble(value);
      else appender.appendVarchar(value);
    }
    appender.endRow();
  }
  return { ok: true };
}

/** The table as queried: each column typed as announced, a date as a timestamp. */
async function finish({ name }) {
  const { staging, columns, appender } = loading.get(name);
  loading.delete(name);
  appender.closeSync();
  const selects = columns.map((column) =>
    column.type === "TIMESTAMP" ? `TRY_CAST(${quote(column.name)} AS TIMESTAMP) AS ${quote(column.name)}` : quote(column.name),
  );
  await connection.run(`CREATE TABLE ${quote(name)} AS SELECT ${selects.join(", ")} FROM ${quote(staging)}`);
  await connection.run(`DROP TABLE ${quote(staging)}`);
  return { ok: true };
}

async function run({ query, maxRows, maxColumns, timeLimitMs, cellLength }) {
  const timer = setTimeout(() => connection.interrupt(), timeLimitMs);
  try {
    // On lines of their own, so a comment closing the query closes only it.
    const reader = await connection.runAndReadAll(`SELECT * FROM (\n${query}\n) AS answer LIMIT ${maxRows + 1}`);
    const names = reader.columnNames();
    const rows = reader.getRowsJson().map((row) =>
      row.slice(0, maxColumns).map((value) => {
        if (value === null || typeof value === "number" || typeof value === "boolean") return value;
        const text = typeof value === "string" ? value : JSON.stringify(value);
        return text.length > cellLength ? `${text.slice(0, cellLength)}...` : text;
      }),
    );
    return { columns: names.slice(0, maxColumns), columnCount: names.length, rows };
  } finally {
    clearTimeout(timer);
  }
}

const handlers = { parse, create, rows, finish, run };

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

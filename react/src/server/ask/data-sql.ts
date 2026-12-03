/**
 * A data table question that the structured query cannot express - a ratio of
 * two columns, a cross-tabulation of three, a derived variable, a join of two
 * tables, a top ten - answered by SQL the model writes, run in a sandbox.
 *
 * The sandbox is an in-memory DuckDB holding only the columns the query
 * names, read from where the runtime stores them as any data table query
 * reads them. Before it runs, DuckDB's own parser reads the query: it must be
 * one SELECT, over the data tables the question's scope allows - by the SQL
 * names findDataColumns gives them - and call no table function (no reading
 * of files). Once the columns are loaded the database is shut off from the
 * file system and network and its configuration locked, and the query runs
 * with a row cap, a memory limit and a time limit. Every result says it was
 * computed by the model's own SQL, and shows that SQL.
 */

import type { DuckDBAppender, DuckDBConnection } from "@duckdb/node-api";
import { DataQueryError, sqlTableNames, type DataColumn, type DataTable, type DataTables, type DataValue } from "./data-tables";

// What a query may hold and return.
const MAX_ROWS = 200;
const SHOWN_ROWS = 60;
const MAX_STAR_COLUMNS = 60;
const MAX_QUERY_VALUES = 20_000_000;
const TIME_LIMIT_MS = 15_000;
const MEMORY_LIMIT = "512MB";
// A column's labels, as a column of its own the query may name.
const LABEL_SUFFIX = " (label)";

interface Parsed {
  tables: Set<string>;
  columns: Set<string>;
  star: boolean;
}

/** Run a model's SELECT over the data tables a scope allows; its result as text. */
export async function runDataSql(
  data: DataTables,
  sql: string,
  allowedTableIds: ReadonlySet<string>,
): Promise<{ text: string; tables: DataTable[] }> {
  const query = sql.trim().replace(/;\s*$/, "");
  if (!query) throw new DataQueryError("Give a SELECT query.");
  const names = sqlTableNames(data.tables);
  const bySqlName = new Map(
    data.tables.filter((table) => allowedTableIds.has(table.id)).map((table) => [names.get(table.id)!, table]),
  );
  // Loaded when a query runs: the console starts where the native module is absent.
  const { DuckDBInstance } = await import("@duckdb/node-api");
  const instance = await DuckDBInstance.create(":memory:");
  const connection = await instance.connect();
  try {
    const parsed = await parse(connection, query);
    const used: DataTable[] = [];
    for (const name of parsed.tables) {
      const table = bySqlName.get(name);
      if (!table) {
        const known = [...bySqlName.keys()].join(", ") || "none";
        throw new DataQueryError(`No data table "${name}" here. Tables you can query: ${known}.`);
      }
      used.push(table);
    }
    if (used.length === 0) throw new DataQueryError("The query reads no data table.");
    let values = 0;
    for (const table of used) {
      const columns = chosenColumns(table, parsed);
      values += columns.length * table.rowCount;
      if (values > MAX_QUERY_VALUES) {
        throw new DataQueryError("This query would read too many values; name fewer columns.");
      }
      await load(connection, data, table, names.get(table.id)!, columns, parsed.columns);
    }
    // Shut the database off from files and network, and keep it so.
    await connection.run(`SET threads = 2; SET memory_limit = '${MEMORY_LIMIT}'; SET enable_external_access = false; SET lock_configuration = true;`);
    const timer = setTimeout(() => connection.interrupt(), TIME_LIMIT_MS);
    let rows: Record<string, unknown>[];
    try {
      const reader = await connection.runAndReadAll(`SELECT * FROM (${query}) AS answer LIMIT ${MAX_ROWS + 1}`);
      rows = reader.getRowObjectsJson() as Record<string, unknown>[];
    } catch (error) {
      throw new DataQueryError(`The query failed: ${error instanceof Error ? error.message.split("\n")[0] : String(error)}`);
    } finally {
      clearTimeout(timer);
    }
    return { text: render(query, used, names, rows), tables: used };
  } finally {
    connection.closeSync();
    instance.closeSync();
  }
}

/** What a query reads, as DuckDB's parser sees it; refused unless it is one SELECT reading no files. */
async function parse(connection: DuckDBConnection, query: string): Promise<Parsed> {
  const reader = await connection.runAndReadAll("SELECT json_serialize_sql($1::VARCHAR) AS tree", [query]);
  const tree = JSON.parse(String(reader.getRowObjects()[0]?.tree ?? "{}")) as Record<string, unknown>;
  if (tree.error) throw new DataQueryError(`The query does not parse: ${String(tree.error_message ?? "syntax error")}`);
  const statements = Array.isArray(tree.statements) ? tree.statements : [];
  if (statements.length !== 1) throw new DataQueryError("Give one SELECT query.");
  const parsed: Parsed = { tables: new Set(), columns: new Set(), star: false };
  const ctes = new Set<string>();
  walk(statements[0], (node) => {
    const type = node.type;
    if (type === "TABLE_FUNCTION") throw new DataQueryError("A query may read only the data tables, not call table functions.");
    if (type === "BASE_TABLE") {
      if (node.schema_name || node.catalog_name) throw new DataQueryError("Name a data table without a schema.");
      parsed.tables.add(String(node.table_name).toLowerCase());
    }
    if (type === "COLUMN_REF" && Array.isArray(node.column_names)) {
      parsed.columns.add(String(node.column_names.at(-1)).toLowerCase());
    }
    if (type === "STAR" || node.class === "STAR") parsed.star = true;
    const map = (node.cte_map as { map?: { key?: string }[] } | undefined)?.map;
    if (Array.isArray(map)) for (const entry of map) if (entry.key) ctes.add(String(entry.key).toLowerCase());
  });
  for (const name of ctes) parsed.tables.delete(name);
  return parsed;
}

function walk(value: unknown, visit: (node: Record<string, unknown>) => void): void {
  if (Array.isArray(value)) {
    for (const item of value) walk(item, visit);
  } else if (value && typeof value === "object") {
    visit(value as Record<string, unknown>);
    for (const item of Object.values(value)) walk(item, visit);
  }
}

/** The table's columns a query names - or, for SELECT *, all of a narrow table's. */
function chosenColumns(table: DataTable, parsed: Parsed): DataColumn[] {
  const named = table.columns.filter(
    (column) => parsed.columns.has(column.name.toLowerCase()) || parsed.columns.has(`${column.name}${LABEL_SUFFIX}`.toLowerCase()),
  );
  if (!parsed.star) return named;
  if (table.columns.length > MAX_STAR_COLUMNS) {
    throw new DataQueryError(`Table "${table.name}" has ${table.columns.length} columns; name the ones the query needs instead of *.`);
  }
  return table.columns;
}

/** Create a table of the columns, in their types, and fill it row by row. */
async function load(
  connection: DuckDBConnection,
  data: DataTables,
  table: DataTable,
  name: string,
  columns: readonly DataColumn[],
  named: ReadonlySet<string>,
): Promise<void> {
  const labelled = columns.filter((column) => Object.keys(column.valueLabels).length > 0 && named.has(`${column.name}${LABEL_SUFFIX}`.toLowerCase()));
  const definitions = [
    `"row_index" INTEGER`,
    ...columns.map((column) => `${quote(column.name)} ${sqlType(column)}`),
    ...labelled.map((column) => `${quote(`${column.name}${LABEL_SUFFIX}`)} VARCHAR`),
  ];
  await connection.run(`CREATE TABLE ${quote(name)} (${definitions.join(", ")})`);
  const values = await data.values.load(columns, table.rowCount);
  const appender: DuckDBAppender = await connection.createAppender(name);
  for (let row = 0; row < table.rowCount; row += 1) {
    appender.appendInteger(row);
    for (const column of columns) append(appender, column, values.get(column.id)?.[row] ?? null);
    for (const column of labelled) {
      const value = values.get(column.id)?.[row] ?? null;
      const label = value === null ? null : column.valueLabels[codeOf(value)] ?? null;
      if (label === null) appender.appendNull();
      else appender.appendVarchar(label);
    }
    appender.endRow();
  }
  appender.closeSync();
}

function append(appender: DuckDBAppender, column: DataColumn, value: DataValue): void {
  if (value === null) {
    appender.appendNull();
  } else if (column.type === "number") {
    const number = typeof value === "number" ? value : Number(value);
    if (Number.isFinite(number)) appender.appendDouble(number);
    else appender.appendNull();
  } else {
    appender.appendVarchar(String(value));
  }
}

function sqlType(column: DataColumn): string {
  // A date column holds ISO text; DuckDB compares and casts it as a date.
  return column.type === "number" ? "DOUBLE" : "VARCHAR";
}

function codeOf(value: DataValue): string {
  if (typeof value === "number") return String(value);
  return String(value).trim();
}

function quote(identifier: string): string {
  return `"${identifier.replace(/"/g, '""')}"`;
}

function render(query: string, tables: readonly DataTable[], names: ReadonlyMap<string, string>, rows: Record<string, unknown>[]): string {
  const sources = tables
    .map((table) => `"${names.get(table.id)}" = data table "${table.name}"${table.documentName ? ` in ${table.documentName}` : ""} (${table.rowCount} rows)`)
    .join("; ");
  const header = [`Computed by your own SQL over ${sources} - check that the query counts what the question asks:`, query];
  if (rows.length === 0) return [...header, "No rows."].join("\n");
  const columns = Object.keys(rows[0]!);
  const shown = rows.slice(0, SHOWN_ROWS);
  const lines = [
    `| ${columns.join(" | ")} |`,
    `| ${columns.map(() => "---").join(" | ")} |`,
    ...shown.map((row) => `| ${columns.map((column) => cell(row[column])).join(" | ")} |`),
  ];
  const more =
    rows.length > MAX_ROWS
      ? [`More than ${MAX_ROWS} rows; ${SHOWN_ROWS} shown. Aggregate or filter the query.`]
      : rows.length > SHOWN_ROWS
        ? [`${rows.length} rows; ${SHOWN_ROWS} shown.`]
        : [];
  return [...header, ...lines, ...more].join("\n");
}

function cell(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "number") return String(Math.round(value * 10_000) / 10_000);
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.replace(/\|/g, "\\|").replace(/\s+/g, " ").slice(0, 120);
}

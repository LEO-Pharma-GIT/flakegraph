/**
 * A data table question that the structured query cannot express - a ratio of
 * two columns, a cross-tabulation of three, a derived variable, a join of two
 * tables, a top ten - answered by SQL the model writes, run in a sandbox.
 *
 * The sandbox is a process of its own (data-sql-worker.mjs) holding an
 * in-memory DuckDB, shut off from files, the network and extensions, its
 * configuration locked. It holds only the columns the query names, read from
 * where the runtime stores them as any data table query reads them, and
 * typed as queryDataTable reads them. Before they are loaded, DuckDB's own
 * parser reads the query: it must be one SELECT, over the data tables the
 * question's scope allows - by the SQL names findDataColumns gives them - and
 * call no table function. The console watches the process and ends it when
 * it holds more memory than a query may, or runs past its time: DuckDB's own
 * memory limit does not count every value a query builds, and a query must
 * never take the console's memory. Every result says it was computed by the
 * model's own SQL, and shows that SQL.
 */

import { execFile, fork, type ChildProcess } from "node:child_process";
import { readFile } from "node:fs/promises";
import path from "node:path";
import {
  DataQueryError,
  sqlTableNames,
  valueCode,
  valueNumber,
  type DataColumn,
  type DataTable,
  type DataTables,
  type DataValue,
} from "./data-tables";

// What a query may hold and return.
const MAX_ROWS = 200;
const SHOWN_ROWS = 60;
const MAX_STAR_COLUMNS = 60;
const MAX_QUERY_VALUES = 20_000_000;
const CELL_LENGTH = 200;
// How long a query may run, and its loading: DuckDB interrupts the query at
// the first; the process is ended at the second.
const TIME_LIMIT_MS = 15_000;
const LOAD_LIMIT_MS = 60_000;
const KILL_GRACE_MS = 5_000;
// What the sandbox may hold, all told, and what DuckDB is told it may.
const PROCESS_MEMORY_BYTES = Number(process.env.FLAKEGRAPH_ASK_SQL_MEMORY_MB ?? 1_536) * 1024 * 1024;
const DUCKDB_MEMORY_LIMIT = "512MB";
const WATCH_INTERVAL_MS = 50;
// Sandboxes at once; more queries wait for one.
const MAX_SANDBOXES = 2;
// A column's labels, as a column of its own the query may name.
const LABEL_SUFFIX = " (label)";
// A data table's SQL name, as sqlTableNames writes it.
const SQL_NAME = /^[a-z_][a-z0-9_]*$/;

// Beside the server as the build copies it (next.config.ts), found at run
// time: the bundler would otherwise try to bundle the script it names.
const workerPath = () => [process.cwd(), "src", "server", "ask", "data-sql-worker.mjs"].join(path.sep);

interface Parsed {
  tables: Set<string>;
  columns: Set<string>;
  /** Tables whose every column the query reads: SELECT *, a NATURAL join, a table as a value. */
  whole: Set<string>;
  star: boolean;
}

interface Loaded {
  name: string;
  type: "DOUBLE" | "VARCHAR" | "TIMESTAMP";
  values: (number | string | null)[];
}

/** Run a model's SELECT over the data tables a scope allows; its result as text. */
export async function runDataSql(
  data: DataTables,
  sql: string,
  allowedTableIds: ReadonlySet<string>,
): Promise<{ text: string; tables: DataTable[] }> {
  const query = sql.trim().replace(/(;\s*)+$/, "");
  if (!query) throw new DataQueryError("Give a SELECT query.");
  const names = sqlTableNames(data.tables);
  const bySqlName = new Map(
    data.tables.filter((table) => allowedTableIds.has(table.id)).map((table) => [names.get(table.id)!, table]),
  );
  return withSandbox(async (sandbox) => {
    const { tree } = await sandbox.call<{ tree: string }>({ op: "parse", query }, LOAD_LIMIT_MS);
    const parsed = parse(tree);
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
    const notes: string[] = [];
    let budget = 0;
    for (const table of used) {
      const sqlName = names.get(table.id)!;
      const columns = chosenColumns(table, parsed, parsed.star || parsed.whole.has(sqlName));
      const loaded = await loadColumns(data, table, columns, parsed.columns, notes);
      budget += loaded.length * table.rowCount;
      if (budget > MAX_QUERY_VALUES) {
        throw new DataQueryError("This query would read too many values; name fewer columns.");
      }
      await sandbox.call({ op: "table", name: sqlName, columns: loaded }, LOAD_LIMIT_MS);
    }
    const result = await sandbox.call<{ columns: string[]; rows: unknown[][] }>(
      { op: "run", query, maxRows: MAX_ROWS, timeLimitMs: TIME_LIMIT_MS, cellLength: CELL_LENGTH },
      TIME_LIMIT_MS + KILL_GRACE_MS,
    );
    return { text: render(query, used, names, result.columns, result.rows, notes), tables: used };
  });
}

// ---------------------------------------------------------------------------
// Reading the query

/** What a query reads, as DuckDB's parser sees it; refused unless it is one SELECT reading no files. */
function parse(text: string): Parsed {
  const tree = JSON.parse(text) as Record<string, unknown>;
  if (tree.error) throw new DataQueryError(`The query does not parse: ${String(tree.error_message ?? "syntax error")}`);
  const statements = Array.isArray(tree.statements) ? tree.statements : [];
  if (statements.length !== 1) throw new DataQueryError("Give one SELECT query.");
  const parsed: Parsed = { tables: new Set(), columns: new Set(), whole: new Set(), star: false };
  const ctes = new Set<string>();
  // What a name in the query may stand for a whole table as: its alias, or its name.
  const aliases = new Map<string, string>();
  const naturals: Record<string, unknown>[] = [];
  const references: string[] = [];
  walk(statements[0], (node) => {
    const type = node.type;
    if (type === "TABLE_FUNCTION") throw new DataQueryError("A query may read only the data tables, not call table functions.");
    if (type === "BASE_TABLE") {
      if (node.schema_name || node.catalog_name) throw new DataQueryError("Name a data table without a schema.");
      const name = String(node.table_name).toLowerCase();
      // A name that is no SQL name is a file DuckDB would read, never a data table.
      if (!SQL_NAME.test(name)) throw new DataQueryError(`Name a data table by its SQL name, not "${node.table_name}".`);
      parsed.tables.add(name);
      aliases.set(String(node.alias || name).toLowerCase(), name);
    }
    if (type === "COLUMN_REF" && Array.isArray(node.column_names)) {
      parsed.columns.add(String(node.column_names.at(-1)).toLowerCase());
      if (node.column_names.length === 1) references.push(String(node.column_names[0]).toLowerCase());
    }
    if (type === "JOIN") {
      for (const column of Array.isArray(node.using_columns) ? node.using_columns : []) parsed.columns.add(String(column).toLowerCase());
      if (node.ref_type === "NATURAL") naturals.push(node);
    }
    if (type === "STAR" || node.class === "STAR") parsed.star = true;
    const map = (node.cte_map as { map?: { key?: string }[] } | undefined)?.map;
    if (Array.isArray(map)) for (const entry of map) if (entry.key) ctes.add(String(entry.key).toLowerCase());
  });
  // A CTE's name is no data table, wherever it is defined: a data table of
  // that name the query also reads is then not loaded and fails as unknown.
  for (const name of ctes) parsed.tables.delete(name);
  // A table named as a value (SELECT v FROM t v) is a row of all its columns.
  for (const reference of references) {
    const table = aliases.get(reference);
    if (table && parsed.tables.has(table)) parsed.whole.add(table);
  }
  for (const join of naturals) {
    walk(join, (node) => {
      if (node.type === "BASE_TABLE") parsed.whole.add(String(node.table_name).toLowerCase());
    });
  }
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

// ---------------------------------------------------------------------------
// Loading the columns it names

/** The table's columns a query names - or, read whole, all of a narrow table's. */
function chosenColumns(table: DataTable, parsed: Parsed, whole: boolean): DataColumn[] {
  if (whole) {
    if (table.columns.length > MAX_STAR_COLUMNS) {
      throw new DataQueryError(`Table "${table.name}" has ${table.columns.length} columns; name the ones the query needs instead of *.`);
    }
    return table.columns;
  }
  const named = table.columns.filter(
    (column) => parsed.columns.has(column.name.toLowerCase()) || parsed.columns.has(`${column.name}${LABEL_SUFFIX}`.toLowerCase()),
  );
  // A query that names none of its columns (COUNT(*)) still reads its rows.
  return named.length > 0 || table.columns.length === 0 ? named : table.columns.slice(0, 1);
}

/**
 * The columns as the sandbox loads them, typed and coded as queryDataTable
 * reads them: a number column's values that write no number are blank, a
 * date is a timestamp, and a coded column named with its label suffix brings
 * its labels. SQL does not tell names apart by case: a column whose name
 * another one already has, but for case, is loaded under a numbered name.
 */
async function loadColumns(
  data: DataTables,
  table: DataTable,
  columns: readonly DataColumn[],
  named: ReadonlySet<string>,
  notes: string[],
): Promise<Loaded[]> {
  const values = await data.values.load(columns, table.rowCount);
  const taken = new Set<string>();
  const unique = (name: string) => {
    let chosen = name;
    for (let index = 2; taken.has(chosen.toLowerCase()); index += 1) chosen = `${name}_${index}`;
    taken.add(chosen.toLowerCase());
    if (chosen !== name) notes.push(`Column "${name}" of ${table.name} is loaded as "${chosen}": another column has its name but for case.`);
    return chosen;
  };
  const loaded: Loaded[] = [];
  for (const column of columns) {
    const raw = values.get(column.id) ?? [];
    const row = (index: number): DataValue => raw[index] ?? null;
    const type = column.type === "number" ? "DOUBLE" : column.type === "date" ? "TIMESTAMP" : "VARCHAR";
    loaded.push({
      name: unique(column.name),
      type,
      values: Array.from({ length: table.rowCount }, (_, index) => {
        const value = row(index);
        if (value === null) return null;
        return type === "DOUBLE" ? valueNumber(value) : String(value);
      }),
    });
  }
  // Labels come after every column, so a column that is itself called
  // "<name> (label)" keeps its name and the labels are not loaded.
  for (const column of columns) {
    const labelName = `${column.name}${LABEL_SUFFIX}`;
    const labels = new Map(Object.entries(column.valueLabels).map(([key, label]) => [valueCode(key).toLowerCase(), label]));
    if (labels.size === 0 || !named.has(labelName.toLowerCase()) || taken.has(labelName.toLowerCase())) continue;
    const raw = values.get(column.id) ?? [];
    loaded.push({
      name: unique(labelName),
      type: "VARCHAR",
      values: Array.from({ length: table.rowCount }, (_, index) => {
        const value = raw[index] ?? null;
        return value === null ? null : (labels.get(valueCode(value).toLowerCase()) ?? null);
      }),
    });
  }
  return loaded;
}

// ---------------------------------------------------------------------------
// The sandbox process

interface Sandbox {
  call<T = Record<string, unknown>>(message: Record<string, unknown>, timeoutMs: number): Promise<T>;
}

let running = 0;
const waiting: (() => void)[] = [];

async function withSandbox<T>(work: (sandbox: Sandbox) => Promise<T>): Promise<T> {
  if (running >= MAX_SANDBOXES) await new Promise<void>((resolve) => waiting.push(resolve));
  running += 1;
  const child = fork(workerPath(), [], {
    // Nothing of the console's environment: no secrets, and no home to name.
    env: {
      NODE_ENV: process.env.NODE_ENV,
      HOME: "/nonexistent",
      FLAKEGRAPH_SQL_SANDBOX: JSON.stringify({ threads: 2, memoryLimit: DUCKDB_MEMORY_LIMIT }),
    },
    execArgv: ["--max-old-space-size=768"],
    serialization: "advanced",
    stdio: ["ignore", "ignore", "pipe", "ipc"],
  });
  const stopped = watch(child);
  try {
    await stopped.ready;
    return await work({
      call: (message, timeoutMs) => stopped.call(message, timeoutMs),
    });
  } finally {
    stopped.end();
    running -= 1;
    waiting.shift()?.();
  }
}

/** Talk to the sandbox, and end it when it holds too much memory or runs too long. */
function watch(child: ChildProcess) {
  let calls = 0;
  let reason: string | null = null;
  const pending = new Map<number, { resolve: (value: unknown) => void; reject: (error: Error) => void; timer: NodeJS.Timeout }>();
  let stderr = "";
  child.stderr?.on("data", (chunk: Buffer) => {
    stderr = (stderr + chunk.toString()).slice(-2_000);
  });
  const fail = (error: Error) => {
    for (const entry of pending.values()) {
      clearTimeout(entry.timer);
      entry.reject(error);
    }
    pending.clear();
  };
  const kill = (why: string) => {
    reason ??= why;
    child.kill("SIGKILL");
  };
  let readyResolve!: () => void;
  let readyReject!: (error: Error) => void;
  const ready = new Promise<void>((resolve, reject) => {
    readyResolve = resolve;
    readyReject = reject;
  });
  child.on("message", (message: { id?: number; ready?: boolean; error?: string }) => {
    if (message.ready) return readyResolve();
    const entry = message.id === undefined ? undefined : pending.get(message.id);
    if (!entry) return;
    pending.delete(message.id!);
    clearTimeout(entry.timer);
    if (message.error !== undefined) {
      entry.reject(
        new DataQueryError(
          /INTERRUPT/.test(message.error)
            ? `The query ran past its ${TIME_LIMIT_MS / 1000} s; make it simpler.`
            : `The query failed: ${message.error}`,
        ),
      );
    }
    else entry.resolve(message);
  });
  child.on("exit", () => {
    clearInterval(meter);
    const error = new DataQueryError(
      reason ?? `The query sandbox stopped${stderr ? `: ${stderr.trim().split("\n").at(-1)}` : ""}.`,
    );
    readyReject(error);
    fail(error);
  });
  child.on("error", (error) => kill(`The query sandbox could not run: ${error.message}`));
  let measuring = false;
  const meter = setInterval(() => {
    if (measuring) return;
    measuring = true;
    void residentBytes(child.pid).then((bytes) => {
      measuring = false;
      if (bytes !== null && bytes > PROCESS_MEMORY_BYTES) {
        kill("The query needs more memory than a data query may use; aggregate, filter, or build smaller values.");
      }
    });
  }, WATCH_INTERVAL_MS);
  meter.unref();
  return {
    ready: Promise.race([
      ready,
      new Promise<void>((_, reject) => setTimeout(() => reject(new DataQueryError("The query sandbox did not start.")), LOAD_LIMIT_MS).unref()),
    ]),
    call<T>(message: Record<string, unknown>, timeoutMs: number): Promise<T> {
      const id = (calls += 1);
      return new Promise<T>((resolve, reject) => {
        const timer = setTimeout(() => kill(`The query ran past its ${Math.round(timeoutMs / 1000)} s; make it simpler.`), timeoutMs);
        pending.set(id, { resolve: resolve as (value: unknown) => void, reject, timer });
        child.send({ ...message, id }, (error) => {
          if (error) kill(`The query sandbox could not be reached: ${error.message}`);
        });
      });
    },
    end() {
      clearInterval(meter);
      if (child.exitCode === null && child.signalCode === null) child.kill("SIGKILL");
    },
  };
}

/** What a process holds in memory: from /proc on Linux, else from ps. */
async function residentBytes(pid: number | undefined): Promise<number | null> {
  if (pid === undefined) return null;
  try {
    const status = await readFile(`/proc/${pid}/status`, "utf8");
    const match = /VmRSS:\s+(\d+)\s+kB/.exec(status);
    return match ? Number(match[1]) * 1024 : null;
  } catch {
    return new Promise((resolve) => {
      execFile("ps", ["-o", "rss=", "-p", String(pid)], (error, stdout) => {
        const kilobytes = Number(stdout.trim());
        resolve(error || !Number.isFinite(kilobytes) ? null : kilobytes * 1024);
      });
    });
  }
}

// ---------------------------------------------------------------------------
// The answer

function render(
  query: string,
  tables: readonly DataTable[],
  names: ReadonlyMap<string, string>,
  columns: readonly string[],
  rows: readonly unknown[][],
  notes: readonly string[],
): string {
  const sources = tables
    .map((table) => `"${names.get(table.id)}" = data table "${table.name}"${table.documentName ? ` in ${table.documentName}` : ""} (${table.rowCount} rows)`)
    .join("; ");
  const header = [`Computed by your own SQL over ${sources} - check that the query counts what the question asks:`, query, ...notes];
  if (rows.length === 0) return [...header, "No rows."].join("\n");
  const shown = rows.slice(0, SHOWN_ROWS);
  const lines = [
    `| ${columns.map(cell).join(" | ")} |`,
    `| ${columns.map(() => "---").join(" | ")} |`,
    ...shown.map((row) => `| ${row.map(cell).join(" | ")} |`),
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
  // Eight significant digits: a p-value of 1e-7 stays one.
  if (typeof value === "number") return String(Number(value.toPrecision(8)));
  const text = typeof value === "string" ? value : JSON.stringify(value);
  return text.replace(/\|/g, "\\|").replace(/\s+/g, " ").slice(0, 120);
}

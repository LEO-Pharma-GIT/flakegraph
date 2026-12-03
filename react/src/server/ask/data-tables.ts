/**
 * The data tables of a graph's data files, and questions answered by
 * aggregating them.
 *
 * A sheet of records - one row per respondent, sample or sale - answers a
 * question by counting, averaging or comparing its values, which reading its
 * rows as text cannot do. Ingestion keeps such a sheet whole: each column with
 * its values and what a codebook says it means (the Python package's
 * `application/data_tables.py`). Here a question finds the columns it is
 * about from what they mean and their profiles, and a structured query - a
 * measure, its filters and groups - reads the values of just the columns it
 * uses from where the runtime stores them and is evaluated over them in
 * memory, the same way in every runtime. Nothing a model writes is ever run
 * as SQL.
 */

import { documentNameIndex } from "@/lib/evidence";
import type { GraphDataset } from "../protocol/schema";
import { dataTableRows, type DataValueSource } from "../graph-retrieval";
import { Bm25Index } from "./bm25";

export type DataValue = number | string | null;
export type ColumnRole = "identifier" | "weight" | "flag" | "dimension" | "measure" | "text";

/** What a column's values look like, stored with it so it can be described unread. */
export interface ColumnProfile {
  /** Rows with a value, and how many of those are numbers. */
  answered: number;
  numbers: number;
  distinct: number;
  /** Whether a 0 occurs: a ticked option that records 0s marks who was asked. */
  zeros: boolean;
  min: number | null;
  max: number | null;
  mean: number | null;
  /** The commonest values as codes, with how many rows have each. */
  top: [string, number][];
}

export interface DataColumn {
  id: string;
  tableId: string;
  position: number;
  name: string;
  label: string | null;
  question: string | null;
  group: string | null;
  type: "number" | "text" | "empty";
  role: ColumnRole;
  /** What each coded value stands for, keyed by the code as text ("1"). */
  valueLabels: Record<string, string>;
  profile: ColumnProfile;
}

export interface DataTable {
  id: string;
  fileId: string;
  documentId: string;
  /** The file the table is in, as citations name it. */
  documentName: string | null;
  name: string;
  sheet: string | null;
  rowCount: number;
  codebook: string | null;
  columns: DataColumn[];
}

export interface DataTables {
  tables: DataTable[];
  byId: Map<string, DataTable>;
  /** One searchable text per column, in `columns` order. */
  columns: DataColumn[];
  index: Bm25Index;
  /** Where the columns' values are read when a query needs them. */
  values: DataValues;
}

const parsed = new WeakMap<GraphDataset, DataTables | null>();

/** The graph's data tables, parsed once per loaded graph; null when it has none. */
export function graphDataTables(dataset: GraphDataset): DataTables | null {
  if (parsed.has(dataset)) return parsed.get(dataset) ?? null;
  const rows = dataTableRows(dataset);
  const tables = rows
    ? dataTablesFromRows(rows.tables, rows.columns, rows.values, documentNameIndex(dataset.documents))
    : null;
  parsed.set(dataset, tables);
  return tables;
}

/** Data tables from their stored rows (`data_tables` and `data_columns`) and where their values are. */
export function dataTablesFromRows(
  tableRows: readonly Record<string, unknown>[],
  columnRows: readonly Record<string, unknown>[],
  source: DataValueSource,
  documentNames: ReadonlyMap<string, string> = new Map(),
): DataTables | null {
  const byId = new Map<string, DataTable>();
  for (const row of tableRows) {
    const id = text(row.id);
    if (!id) continue;
    const documentId = text(row.document_id) || text(row.file_id);
    byId.set(id, {
      id,
      fileId: text(row.file_id),
      documentId,
      documentName: documentNames.get(documentId) ?? null,
      name: text(row.name) || "table",
      sheet: optional(row.sheet),
      rowCount: Number(row.row_count ?? 0),
      codebook: optional(row.codebook),
      columns: [],
    });
  }
  for (const row of columnRows) {
    const table = byId.get(text(row.table_id));
    if (!table) continue;
    table.columns.push({
      id: text(row.id),
      tableId: table.id,
      position: Number(row.position ?? table.columns.length),
      name: text(row.name),
      label: optional(row.label),
      question: optional(row.question),
      group: optional(row.group_name),
      type: (text(row.type) || "empty") as DataColumn["type"],
      role: (text(row.role) || "measure") as ColumnRole,
      valueLabels: jsonObject(row.value_labels_json),
      profile: columnProfile(row.profile_json),
    });
  }
  const tables = [...byId.values()].filter((table) => table.columns.length > 0);
  if (tables.length === 0) return null;
  for (const table of tables) table.columns.sort((a, b) => a.position - b.position);
  const columns = tables.flatMap((table) => table.columns);
  const index = new Bm25Index(columns.map(columnSearchText));
  return {
    tables,
    byId: new Map(tables.map((table) => [table.id, table])),
    columns,
    index,
    values: new DataValues(source),
  };
}

// The values a loaded graph keeps decoded between questions, at most.
const CACHED_VALUES = 4_000_000;

/**
 * A graph's column values, read from their source the first time a query
 * uses them and kept for the next, the least recently used going first.
 */
export class DataValues {
  private readonly cached = new Map<string, DataValue[]>();
  private size = 0;

  constructor(private readonly source: DataValueSource) {}

  /** Each column's values, one per row of its table (null for a blank). */
  async load(columns: readonly DataColumn[], rowCount: number): Promise<Map<string, DataValue[]>> {
    const loaded = new Map<string, DataValue[]>();
    const missing: DataColumn[] = [];
    for (const column of columns) {
      const values = this.cached.get(column.id);
      if (values) {
        // Used again: the most recent now.
        this.cached.delete(column.id);
        this.cached.set(column.id, values);
        loaded.set(column.id, values);
      } else if (!loaded.has(column.id)) {
        missing.push(column);
      }
    }
    if (missing.length > 0) {
      const assembled = new Map(missing.map((column) => [column.id, new Array<DataValue>(rowCount).fill(null)]));
      for (const segment of await this.source.segments(missing.map((column) => column.id))) {
        const values = assembled.get(segment.columnId);
        if (!values) continue;
        jsonArray(segment.valuesJson).forEach((value, offset) => {
          const row = segment.rowStart + offset;
          if (row < values.length) values[row] = value;
        });
      }
      for (const [id, values] of assembled) {
        loaded.set(id, values);
        this.remember(id, values);
      }
    }
    return loaded;
  }

  private remember(id: string, values: DataValue[]): void {
    this.cached.set(id, values);
    this.size += values.length;
    for (const [oldest, dropped] of this.cached) {
      if (this.size <= CACHED_VALUES || oldest === id) break;
      this.cached.delete(oldest);
      this.size -= dropped.length;
    }
  }
}

function columnSearchText(column: DataColumn): string {
  // A name's parts are words too: "S08_oral_JAK" is found by "oral JAK", and
  // "MRK_QCountry" by "country".
  const name = `${column.name} ${column.name
    .replace(/[_.]+/g, " ")
    .replace(/([a-z])([A-Z])/g, "$1 $2")
    .replace(/([A-Z]+)([A-Z][a-z])/g, "$1 $2")}`;
  return [name, column.label, column.question, column.group, ...Object.values(column.valueLabels)]
    .filter(Boolean)
    .join(" ");
}

// ---------------------------------------------------------------------------
// Finding columns

export interface ColumnSearch {
  query?: string;
  tableId?: string;
  documentIds?: readonly string[];
  limit?: number;
}

/** The columns a question is about, best first, each with what its values look like. */
export function findDataColumns(data: DataTables, search: ColumnSearch): { text: string; tables: DataTable[] } {
  const limit = Math.min(Math.max(search.limit ?? 25, 1), 80);
  const allowed = allowedTables(data, search.documentIds, search.tableId);
  let columns: DataColumn[];
  if (search.query?.trim()) {
    const ranked = data.index.search(search.query, limit * 2, (position) => allowed.has(data.columns[position]!.tableId));
    columns = ranked.map((hit) => data.columns[hit.position]!).slice(0, limit);
  } else {
    columns = data.columns.filter((column) => allowed.has(column.tableId)).slice(0, limit);
  }
  const tables = [...new Set(columns.map((column) => column.tableId))].map((id) => data.byId.get(id)!);
  const sections = tables.map((table) => {
    const lines = columns.filter((column) => column.tableId === table.id).map((column) => `- ${describeColumn(column, table.rowCount)}`);
    return [tableHeading(table), ...lines].join("\n");
  });
  return { text: sections.join("\n\n"), tables };
}

/** Every data table a scope allows, as a short list for the model's instructions. */
export function dataTableOverview(data: DataTables, documentIds?: readonly string[]): string {
  const allowed = allowedTables(data, documentIds);
  return data.tables
    .filter((table) => allowed.has(table.id))
    .slice(0, 30)
    .map((table) => `- ${tableHeading(table).replace(/^## /, "")}`)
    .join("\n");
}

function allowedTables(data: DataTables, documentIds?: readonly string[], tableId?: string): Set<string> {
  return new Set(
    data.tables
      .filter((table) => !documentIds?.length || documentIds.includes(table.documentId))
      .filter((table) => !tableId || table.id === tableId || sameText(table.name, tableId))
      .map((table) => table.id),
  );
}

function tableHeading(table: DataTable): string {
  const weight = table.columns.find((column) => column.role === "weight");
  const file = table.documentName ? `in ${table.documentName}, ` : "";
  return (
    `## Data table "${table.name}" (${file}table ${table.id}, document ${table.documentId}): ` +
    `${table.rowCount.toLocaleString("en-US")} rows, ${table.columns.length.toLocaleString("en-US")} columns` +
    (table.codebook ? `, labels from codebook "${table.codebook}"` : ", no codebook: codes are unlabelled") +
    (weight ? `, weight column ${weight.name}` : "")
  );
}

function describeColumn(column: DataColumn, rowCount: number): string {
  const parts = [`${column.name} [${column.role}]`];
  if (column.label) parts.push(column.label);
  if (column.question && column.question !== column.label) parts.push(`question: ${clip(column.question, 220)}`);
  const { profile } = column;
  parts.push(`answered by ${profile.answered} of ${rowCount} rows`);
  const labels = Object.entries(column.valueLabels);
  if (labels.length > 0) {
    parts.push(`codes: ${labels.slice(0, 12).map(([code, label]) => `${code} = ${clip(label, 60)}`).join("; ")}${labels.length > 12 ? "; ..." : ""}`);
  } else if (column.type === "number" && profile.numbers > 0) {
    if (profile.distinct <= profile.top.length) {
      const codes = profile.top.map(([value]) => value).sort((a, b) => Number(a) - Number(b));
      parts.push(`values: ${codes.join(", ")}`);
    } else {
      parts.push(`min ${round(profile.min ?? 0)}, max ${round(profile.max ?? 0)}, mean ${round(profile.mean ?? 0)}`);
    }
  } else if (column.type === "text" && profile.answered > 0) {
    const top = profile.top.slice(0, 8).map(([value, count]) => `${clip(value, 40)} (${count})`);
    parts.push(`values: ${top.join("; ")}${profile.distinct > top.length ? `; ... ${profile.distinct} different` : ""}`);
  }
  return parts.join(" | ");
}

/**
 * The data tables of the documents a step's tool results name, for a reminder
 * that their numbers are computed rather than read: a reading of a data file
 * sees its description, not its values.
 */
export function dataTablesNamed(data: DataTables, outputs: readonly unknown[]): DataTable[] {
  const seen = outputs.map((output) => JSON.stringify(output ?? "")).join("\n");
  return data.tables.filter((table) => seen.includes(table.documentId));
}

/** What the agent is reminded of when the documents it read hold data tables. */
export function dataTableReminder(tables: readonly DataTable[]): string {
  const listed = tables.map((table) => `- ${tableHeading(table).replace(/^## /, "")}`).join("\n");
  return `The documents read include data tables, whose values a reading does not show:
${listed}
If the question asks for a number they hold - a count, share, average or comparison across respondents or records - compute it with queryDataTable before answering, finding its columns with findDataColumns first if you have not. A table's description and codebook give no counts: never say a number cannot be given because they do not state it. Otherwise answer now.`;
}

// ---------------------------------------------------------------------------
// Querying

export const MEASURES = ["count", "share", "mean", "median", "sum", "min", "max", "distribution"] as const;
export type Measure = (typeof MEASURES)[number];
export const FILTER_OPERATIONS = ["in", "not_in", "between", "answered", "unanswered"] as const;

export interface DataFilter {
  column: string;
  op: (typeof FILTER_OPERATIONS)[number];
  values?: (string | number)[];
  min?: number;
  max?: number;
}

export interface DataQuery {
  table: string;
  measure: Measure;
  /** The columns measured; each gets its own result (the options of a grid, say). */
  columns?: string[];
  /** For a share: the values that count (codes or their labels). */
  values?: (string | number)[];
  filters?: DataFilter[];
  groupBy?: string[];
  /** Whether rows count with the table's weight column; default yes when it has one. */
  weighted?: boolean;
  /** For a share: of the rows that answered the column, or of every row. */
  base?: "answered" | "all";
}

export interface DataResultRow {
  group: Record<string, string>;
  column?: string;
  value?: string;
  result: number | null;
  /** Whether the result is a share of the rows (0 to 1), shown with its count. */
  share?: boolean;
  /** Rows the result is over, unweighted, and their weighted total. */
  n: number;
  weightedN?: number;
  count?: number;
}

export interface DataQueryResult {
  table: DataTable;
  definition: string;
  rows: DataResultRow[];
  notes: string[];
}

export class DataQueryError extends Error {}

const MAX_RESULT_ROWS = 120;
const MAX_GROUP_BY = 2;

/** Evaluate a structured query over the values of the data table columns it uses. */
export async function queryDataTable(
  data: DataTables,
  query: DataQuery,
  documentIds?: readonly string[],
): Promise<DataQueryResult> {
  const allowed = allowedTables(data, documentIds);
  const table = data.tables.find(
    (candidate) => allowed.has(candidate.id) && (candidate.id === query.table || sameText(candidate.name, query.table)),
  );
  if (!table) {
    throw new DataQueryError(`No data table "${query.table}" here. Find one with findDataColumns.`);
  }
  const notes: string[] = [];
  const column = (name: string) => resolveColumn(table, name);
  const measured = (query.columns ?? []).map(column);
  if (query.measure !== "count" && measured.length === 0) {
    throw new DataQueryError(`A ${query.measure} needs the columns it measures.`);
  }
  const groups = (query.groupBy ?? []).slice(0, MAX_GROUP_BY).map(column);
  const weight = query.weighted === false ? undefined : table.columns.find((candidate) => candidate.role === "weight");
  const filters = (query.filters ?? []).map((filter) => ({ filter, column: column(filter.column) }));
  if (query.measure === "share" && !query.values?.length) {
    const unflagged = measured.find((target) => target.role !== "flag");
    if (unflagged) throw new DataQueryError(`A share of ${unflagged.name} needs the values that count (codes or labels).`);
  }
  const used = [...measured, ...groups, ...filters.map(({ column: target }) => target), ...(weight ? [weight] : [])];
  const loaded = await data.values.load(used, table.rowCount);
  const valuesOf = (target: DataColumn) => loaded.get(target.id)!;
  const rowWeight = (row: number) => {
    if (!weight) return 1;
    const value = valuesOf(weight)[row];
    return typeof value === "number" && Number.isFinite(value) ? value : 0;
  };
  // The rows every filter keeps.
  const kept: number[] = [];
  for (let row = 0; row < table.rowCount; row += 1) {
    if (filters.every(({ filter, column: target }) => passes(filter, target, valuesOf(target)[row] ?? null))) kept.push(row);
  }
  // Rows by group, a row without a value for a group column in none.
  const grouped = new Map<string, { group: Record<string, string>; rows: number[] }>();
  let ungrouped = 0;
  for (const row of kept) {
    const values = groups.map((target) => valuesOf(target)[row] ?? null);
    if (values.some((value) => value === null)) {
      ungrouped += 1;
      continue;
    }
    const key = values.map((value) => code(value!)).join("\u0000");
    const entry = grouped.get(key) ?? {
      group: Object.fromEntries(groups.map((target, index) => [target.name, labelled(target, values[index]!)])),
      rows: [],
    };
    entry.rows.push(row);
    grouped.set(key, entry);
  }
  if (ungrouped > 0) notes.push(`${ungrouped} rows have no value for ${groups.map((target) => target.name).join(" or ")} and are in no group.`);
  const results: DataResultRow[] = [];
  for (const { group, rows } of grouped.values()) {
    if (query.measure === "count") {
      if (measured.length === 0) {
        results.push({ group, result: sum(rows.map(rowWeight)), n: rows.length, ...(weight ? { weightedN: sum(rows.map(rowWeight)) } : {}) });
      }
      for (const target of measured) {
        const answered = rows.filter((row) => valuesOf(target)[row] !== null);
        results.push({ group, column: target.name, result: sum(answered.map(rowWeight)), n: answered.length, ...(weight ? { weightedN: sum(answered.map(rowWeight)) } : {}) });
      }
      continue;
    }
    for (const target of measured) {
      results.push(...measure(query, target, valuesOf(target), rows, group, rowWeight, weight !== undefined, notes));
    }
  }
  results.sort((a, b) => groupOrder(a.group).localeCompare(groupOrder(b.group)) || 0);
  if (results.length > MAX_RESULT_ROWS) {
    notes.push(`Showing ${MAX_RESULT_ROWS} of ${results.length} results; narrow the query for the rest.`);
    results.length = MAX_RESULT_ROWS;
  }
  return { table, definition: definition(table, query, measured, groups, filters, weight), rows: results, notes };
}

function measure(
  query: DataQuery,
  target: DataColumn,
  values: readonly DataValue[],
  rows: number[],
  group: Record<string, string>,
  rowWeight: (row: number) => number,
  weighted: boolean,
  notes: string[],
): DataResultRow[] {
  const answered = rows.filter((row) => values[row] !== null);
  const withWeights = (subset: number[]) => (weighted ? { weightedN: round(sum(subset.map(rowWeight))) } : {});
  if (query.measure === "distribution") {
    const totals = new Map<string, { value: DataValue; weight: number; count: number }>();
    for (const row of answered) {
      const value = values[row]!;
      const key = code(value);
      const entry = totals.get(key) ?? { value, weight: 0, count: 0 };
      entry.weight += rowWeight(row);
      entry.count += 1;
      totals.set(key, entry);
    }
    const base = sum(answered.map(rowWeight));
    return [...totals.values()]
      .sort((a, b) => b.weight - a.weight)
      .map((entry) => ({
        group,
        column: target.name,
        value: labelled(target, entry.value),
        result: base > 0 ? entry.weight / base : null,
        share: true,
        count: entry.count,
        n: answered.length,
        ...withWeights(answered),
      }));
  }
  if (query.measure === "share") {
    const base = query.base ?? defaultBase(target);
    const over = base === "all" ? rows : answered;
    if (base === "answered" && answered.length < rows.length) {
      notes.push(`${target.name}: ${rows.length - answered.length} of ${rows.length} rows have no value (not asked or skipped) and are outside the base.`);
    }
    const wanted = query.values?.length ? query.values.map((value) => wantedCode(target, value)) : null;
    const hit = (value: DataValue) =>
      value !== null && (wanted ? wanted.includes(code(value)) : value !== 0 && value !== "0");
    const yes = over.filter((row) => hit(values[row] ?? null));
    const denominator = sum(over.map(rowWeight));
    if (base === "all" && target.role !== "flag" && answered.length < rows.length) {
      notes.push(`${target.name}: rows that did not answer count in the base.`);
    }
    return [
      {
        group,
        column: target.name,
        ...(wanted ? { value: wanted.map((value) => labelled(target, value)).join(" or ") } : {}),
        result: denominator > 0 ? sum(yes.map(rowWeight)) / denominator : null,
        share: true,
        count: yes.length,
        n: over.length,
        ...withWeights(over),
      },
    ];
  }
  const numbers = answered.filter((row) => typeof values[row] === "number");
  if (numbers.length < answered.length) notes.push(`${target.name}: ${answered.length - numbers.length} values that are not numbers are left out.`);
  const measured = numbers.map((row) => values[row] as number);
  const weights = numbers.map(rowWeight);
  let result: number | null = null;
  if (measured.length > 0) {
    if (query.measure === "mean") result = sum(measured.map((value, index) => value * weights[index]!)) / Math.max(sum(weights), Number.EPSILON);
    if (query.measure === "sum") result = sum(measured.map((value, index) => value * weights[index]!));
    if (query.measure === "min") result = measured.reduce((low, value) => Math.min(low, value), Infinity);
    if (query.measure === "max") result = measured.reduce((high, value) => Math.max(high, value), -Infinity);
    if (query.measure === "median") result = weightedMedian(measured, weights);
  }
  return [{ group, column: target.name, result, n: measured.length, ...withWeights(numbers) }];
}

/**
 * Whom a share is of when the query does not say. A ticked option recorded as
 * 1 or blank is a share of every row, a blank being an option not ticked; one
 * that also records 0 marks who was asked and did not tick it, so its blanks
 * were not asked, and like any other answer it is a share of those who answered.
 */
function defaultBase(column: DataColumn): "all" | "answered" {
  return column.role === "flag" && !column.profile.zeros ? "all" : "answered";
}

function passes(filter: DataFilter, column: DataColumn, value: DataValue): boolean {
  switch (filter.op) {
    case "answered":
      return value !== null;
    case "unanswered":
      return value === null;
    case "between": {
      if (typeof value !== "number") return false;
      return (filter.min === undefined || value >= filter.min) && (filter.max === undefined || value <= filter.max);
    }
    case "in":
    case "not_in": {
      const wanted = (filter.values ?? []).map((item) => wantedCode(column, item));
      const inside = value !== null && wanted.includes(code(value));
      return filter.op === "in" ? inside : value !== null && !inside;
    }
  }
}

function resolveColumn(table: DataTable, name: string): DataColumn {
  const found =
    table.columns.find((column) => column.name === name) ??
    table.columns.find((column) => sameText(column.name, name)) ??
    table.columns.find((column) => column.label !== null && sameText(column.label, name));
  if (!found) {
    throw new DataQueryError(`Table "${table.name}" has no column "${name}". Find its columns with findDataColumns.`);
  }
  return found;
}

/** A wanted value as the code it matches: a code as given, or the code whose label it is. */
function wantedCode(column: DataColumn, value: string | number): string {
  const given = code(value);
  const labels = Object.entries(column.valueLabels);
  if (labels.length === 0 || column.valueLabels[given] !== undefined) return given;
  const exact = labels.filter(([, label]) => sameText(label, String(value)));
  if (exact.length === 1) return exact[0]![0];
  const partial = labels.filter(([, label]) => label.toLowerCase().includes(String(value).toLowerCase().trim()));
  return partial.length === 1 ? partial[0]![0] : given;
}

function labelled(column: DataColumn, value: DataValue | string): string {
  if (value === null) return "";
  const key = code(value);
  const label = column.valueLabels[key];
  return label ? `${label} (${key})` : key;
}

function definition(
  table: DataTable,
  query: DataQuery,
  measured: DataColumn[],
  groups: DataColumn[],
  filters: { filter: DataFilter; column: DataColumn }[],
  weight: DataColumn | undefined,
): string {
  const named = (column: DataColumn) => (column.label ? `${column.name} (${column.label})` : column.name);
  const parts = [`${query.measure}${measured.length ? ` of ${measured.map(named).join(", ")}` : " of rows"}`];
  if (query.measure === "share" && query.values?.length && measured[0]) {
    parts.push(`counting ${query.values.map((value) => labelled(measured[0]!, wantedCode(measured[0]!, value))).join(" or ")}`);
  }
  if (query.measure === "share") {
    const bases = new Set(measured.map((column) => query.base ?? defaultBase(column)));
    parts.push(`base: ${[...bases].map((base) => (base === "all" ? "all rows" : "rows that answered")).join(" or ")}`);
  }
  if (filters.length > 0) {
    parts.push(
      "where " +
        filters
          .map(({ filter, column }) => {
            if (filter.op === "between") return `${column.name} between ${filter.min ?? "-inf"} and ${filter.max ?? "inf"}`;
            if (filter.op === "answered" || filter.op === "unanswered") return `${column.name} ${filter.op}`;
            const values = (filter.values ?? []).map((value) => labelled(column, wantedCode(column, value))).join(", ");
            return `${column.name} ${filter.op === "in" ? "is" : "is not"} ${values}`;
          })
          .join(" and "),
    );
  }
  if (groups.length > 0) parts.push(`by ${groups.map(named).join(" and ")}`);
  parts.push(weight ? `weighted by ${weight.name}` : "unweighted");
  const file = table.documentName ? ` in ${table.documentName}` : "";
  return `Data table "${table.name}"${file} (${table.rowCount} rows): ${parts.join("; ")}.`;
}

/** The result as the model reads it: the definition, then one line per result. */
export function renderDataResult(result: DataQueryResult): string {
  const percent = (value: number) => `${round(value * 100)}%`;
  const lines = result.rows.map((row) => {
    const group = Object.entries(row.group).map(([name, value]) => `${name} = ${value}`).join(", ");
    const subject = [group, row.column, row.value].filter(Boolean).join(" | ");
    const shown =
      row.result === null
        ? "no values"
        : row.share
          ? `${percent(row.result)} (${row.count ?? "?"} of n = ${row.n})`
          : `${round(row.result)} (n = ${row.n})`;
    const weighted = row.weightedN !== undefined ? `, weighted n = ${round(row.weightedN)}` : "";
    return `- ${subject || "all rows"}: ${shown}${weighted}`;
  });
  return [result.definition, ...lines, ...result.notes.map((note) => `Note: ${note}`)].join("\n");
}

// ---------------------------------------------------------------------------
// Helpers

function code(value: DataValue | string): string {
  if (value === null) return "";
  if (typeof value === "number") return String(value);
  const trimmed = value.trim();
  const number = Number(trimmed);
  return trimmed !== "" && Number.isFinite(number) && /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(trimmed)
    ? code(number)
    : trimmed;
}

function weightedMedian(values: number[], weights: number[]): number | null {
  const order = values.map((value, index) => ({ value, weight: weights[index]! })).sort((a, b) => a.value - b.value);
  const total = sum(order.map((item) => item.weight));
  if (total <= 0) return null;
  let running = 0;
  for (const item of order) {
    running += item.weight;
    if (running >= total / 2) return item.value;
  }
  return order.at(-1)?.value ?? null;
}

function groupOrder(group: Record<string, string>): string {
  return Object.values(group).join("\u0000");
}

function sum(values: number[]): number {
  let total = 0;
  for (const value of values) total += value;
  return total;
}

function round(value: number): number {
  return Math.round(value * 100) / 100;
}

function clip(value: string, limit: number): string {
  const single = value.replace(/\s+/g, " ").trim();
  return single.length <= limit ? single : `${single.slice(0, limit - 1).trimEnd()}…`;
}

function sameText(a: string, b: string): boolean {
  return a.trim().toLowerCase() === b.trim().toLowerCase();
}

function text(value: unknown): string {
  return value === null || value === undefined ? "" : String(value);
}

function optional(value: unknown): string | null {
  const result = text(value).trim();
  return result ? result : null;
}

function jsonObject(value: unknown): Record<string, string> {
  const parsed = parseJson(value);
  return parsed && typeof parsed === "object" && !Array.isArray(parsed)
    ? Object.fromEntries(Object.entries(parsed as Record<string, unknown>).map(([key, item]) => [key, String(item)]))
    : {};
}

function columnProfile(value: unknown): ColumnProfile {
  const parsed = parseJson(value);
  const profile = parsed && typeof parsed === "object" && !Array.isArray(parsed) ? (parsed as Record<string, unknown>) : {};
  const count = (key: string) => (typeof profile[key] === "number" ? (profile[key] as number) : 0);
  const number = (key: string) => (typeof profile[key] === "number" ? (profile[key] as number) : null);
  const top = Array.isArray(profile.top)
    ? profile.top
        .filter((item): item is unknown[] => Array.isArray(item) && item.length === 2)
        .map((item) => [String(item[0]), Number(item[1]) || 0] as [string, number])
    : [];
  return {
    answered: count("answered"),
    numbers: count("numbers"),
    distinct: count("distinct"),
    zeros: profile.zeros === true,
    min: number("min"),
    max: number("max"),
    mean: number("mean"),
    top,
  };
}

function jsonArray(value: unknown): DataValue[] {
  const parsed = parseJson(value);
  return Array.isArray(parsed)
    ? parsed.map((item) => (typeof item === "number" || typeof item === "string" ? item : null))
    : [];
}

function parseJson(value: unknown): unknown {
  if (typeof value !== "string") return value;
  try {
    return JSON.parse(value) as unknown;
  } catch {
    return null;
  }
}

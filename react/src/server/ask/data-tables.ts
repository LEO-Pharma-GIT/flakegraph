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
import { dataTableLinks, documentsRead, type DataTableLinks } from "./data-links";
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
  /** Under a value, the other spellings of it ingestion merged into it ("Germany": ["DE"]). */
  spellings: Record<string, string[]>;
}

export interface DataColumn {
  id: string;
  tableId: string;
  position: number;
  name: string;
  label: string | null;
  question: string | null;
  group: string | null;
  type: "number" | "text" | "date" | "empty";
  role: ColumnRole;
  /** What each coded value stands for, keyed by the code as text ("1"). */
  valueLabels: Record<string, string>;
  profile: ColumnProfile;
  /** What the column holds and its unit, where its semantic model says. */
  description: string | null;
  unit: string | null;
}

/** A measure a table's semantic model names: a query to run by its name. */
export interface DataMeasure {
  name: string;
  description: string;
  measure: Measure;
  columns: string[];
  values?: string[];
  filters?: DataFilter[];
  base?: DataBase;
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
  /** The table's semantic model: what it records, what a row is, its time and key columns, named measures. */
  description: string | null;
  grain: string | null;
  timeColumn: string | null;
  keyColumns: string[];
  measures: DataMeasure[];
  /** Whether a model wrote it, or rules alone. */
  modelled: boolean;
}

export interface DataTables {
  tables: DataTable[];
  byId: Map<string, DataTable>;
  /** One searchable text per column, in `columns` order. */
  columns: DataColumn[];
  index: Bm25Index;
  /** Where the columns' values are read when a query needs them. */
  values: DataValues;
  /** The documents and graph entities each table is linked to (data-links.ts). */
  links: DataTableLinks;
  documentNames: ReadonlyMap<string, string>;
}

const parsed = new WeakMap<GraphDataset, DataTables | null>();

/** The graph's data tables, parsed once per loaded graph; null when it has none. */
export function graphDataTables(dataset: GraphDataset): DataTables | null {
  if (parsed.has(dataset)) return parsed.get(dataset) ?? null;
  const rows = dataTableRows(dataset);
  const tables = rows
    ? dataTablesFromRows(rows.tables, rows.columns, rows.values, documentNameIndex(dataset.documents))
    : null;
  // A table names its document by file id; the graph's document row may have
  // an id of its own (Snowflake's is a hash of the graph and file), and that
  // id is the one reading tools, citations and scopes use.
  const byFile = new Map(
    dataset.documents
      .filter((document) => document.file_id != null && document.id != null)
      .map((document) => [String(document.file_id), String(document.id)]),
  );
  for (const table of tables?.tables ?? []) {
    table.documentId = byFile.get(table.fileId) ?? table.documentId;
  }
  if (tables) tables.links = dataTableLinks(dataset, tables.tables);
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
      description: optional(row.description),
      grain: optional(row.grain),
      timeColumn: optional(row.time_column),
      keyColumns: jsonStrings(row.key_columns_json),
      measures: jsonMeasures(row.measures_json),
      modelled: text(row.model_source) === "model",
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
      description: optional(row.description),
      unit: optional(row.unit),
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
    links: { documents: new Map(), entities: new Map() },
    documentNames,
  };
}

// The values a loaded graph keeps decoded between questions, at most.
const CACHED_VALUES = 4_000_000;

/** The stored values of a column that has some could not be read. */
export class DataValuesMissingError extends Error {}

/**
 * A graph's column values, read from their source the first time a query
 * uses them and kept for the next, the least recently used going first. Two
 * questions that need one column at once share its read.
 */
export class DataValues {
  private readonly cached = new Map<string, DataValue[]>();
  private readonly pending = new Map<string, Promise<DataValue[]>>();
  private size = 0;

  constructor(private readonly source: DataValueSource) {}

  /** Each column's values, one per row of its table (null for a blank). */
  async load(columns: readonly DataColumn[], rowCount: number): Promise<Map<string, DataValue[]>> {
    const unique = [...new Map(columns.map((column) => [column.id, column])).values()];
    // Each column's values as this load holds them: what the cache holds now,
    // or the read under way. The cache may drop a column before this load is
    // done with it - a query can use more values than the cache keeps - so
    // the load keeps its own hold on every one.
    const held = new Map<string, DataValue[] | Promise<DataValue[]>>();
    const missing: DataColumn[] = [];
    for (const column of unique) {
      const cached = this.cached.get(column.id);
      if (cached) {
        // Used again: the most recent now.
        this.cached.delete(column.id);
        this.cached.set(column.id, cached);
        held.set(column.id, cached);
      } else if (this.pending.has(column.id)) {
        held.set(column.id, this.pending.get(column.id)!);
      } else {
        missing.push(column);
      }
    }
    if (missing.length > 0) {
      const read = this.read(missing, rowCount);
      for (const column of missing) {
        const one = read.then((values) => values.get(column.id)!);
        this.pending.set(column.id, one);
        held.set(column.id, one);
        // Settled either way, the read is no longer pending; a failed one is not kept.
        void one.then(
          (values) => {
            this.pending.delete(column.id);
            this.remember(column.id, values);
          },
          () => this.pending.delete(column.id),
        );
      }
    }
    const loaded = new Map<string, DataValue[]>();
    for (const [id, values] of held) loaded.set(id, await values);
    return loaded;
  }

  private async read(columns: readonly DataColumn[], rowCount: number): Promise<Map<string, DataValue[]>> {
    const assembled = new Map(columns.map((column) => [column.id, new Array<DataValue>(rowCount).fill(null)]));
    const seen = new Set<string>();
    for (const segment of await this.source.segments(columns.map((column) => column.id))) {
      const values = assembled.get(segment.columnId);
      if (!values) continue;
      seen.add(segment.columnId);
      jsonArray(segment.valuesJson).forEach((value, offset) => {
        const row = segment.rowStart + offset;
        if (row < values.length) values[row] = value;
      });
    }
    // A column whose profile counts values and that reads as none was not
    // found where its values are stored: an error, not a column of blanks.
    const lost = columns.filter((column) => column.profile.answered > 0 && !seen.has(column.id));
    if (lost.length > 0) {
      throw new DataValuesMissingError(
        `The stored values of ${lost.map((column) => column.name).join(", ")} could not be read; the graph's data values may be missing or being rewritten.`,
      );
    }
    return assembled;
  }

  private remember(id: string, values: DataValue[]): void {
    const replaced = this.cached.get(id);
    if (replaced) this.size -= replaced.length;
    this.cached.delete(id);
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
  return [name, column.label, column.question, column.group, column.description, ...Object.values(column.valueLabels)]
    .filter(Boolean)
    .join(" ");
}

/** The name each data table goes by in SQL: its name made a plain identifier, unique. */
export function sqlTableNames(tables: readonly DataTable[]): Map<string, string> {
  const names = new Map<string, string>();
  const used = new Set<string>();
  for (const table of tables) {
    const base =
      table.name
        .toLowerCase()
        .normalize("NFKD")
        .replace(/[^a-z0-9]+/g, "_")
        .replace(/^_+|_+$/g, "")
        .replace(/^(\d)/, "t_$1") || "data_table";
    let name = base;
    for (let index = 2; used.has(name); index += 1) name = `${base}_${index}`;
    used.add(name);
    names.set(table.id, name);
  }
  return names;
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
    return [tableHeading(table, data, { scope: search.documentIds, names: true }), ...lines].join("\n");
  });
  // Two files may code the same thing differently, or one leave its codes
  // unlabelled: a label read under one table's heading decodes nothing in another.
  const apart =
    tables.length > 1
      ? [`Columns of ${tables.length} tables, each under its own heading. A code's label holds only in its own table: never read one table's codes with another's labels.`]
      : [];
  return { text: [...apart, ...sections].join("\n\n"), tables };
}

/** Every data table a scope allows, as a short list for the model's instructions. */
export function dataTableOverview(data: DataTables, documentIds?: readonly string[]): string {
  const allowed = allowedTables(data, documentIds);
  return data.tables
    .filter((table) => allowed.has(table.id))
    .slice(0, 30)
    .map((table) => `- ${tableHeading(table, data, { scope: documentIds }).replace(/^## /, "")}`)
    .join("\n");
}

/**
 * The tables a scope allows: every table when no documents are named, and
 * otherwise only those of the named documents - none for an empty list.
 */
function allowedTables(data: DataTables, documentIds?: readonly string[], tableId?: string): Set<string> {
  return new Set(
    data.tables
      .filter((table) => documentIds === undefined || documentIds.includes(table.documentId))
      .filter((table) => !tableId || table.id === tableId || sameText(table.name, tableId))
      .map((table) => table.id),
  );
}

interface HeadingOptions {
  /** The documents the asker's scope leaves: links to others are not named. */
  scope?: readonly string[];
  /** Whether linked documents and entities are named, or only counted. */
  names?: boolean;
}

function tableHeading(table: DataTable, data?: DataTables, options: HeadingOptions = {}): string {
  const weight = table.columns.find((column) => column.role === "weight");
  const file = table.documentName ? `in ${table.documentName}, ` : "";
  const sqlName = data ? sqlTableNames(data.tables).get(table.id) : undefined;
  return (
    `## Data table "${table.name}" (${file}table ${table.id}, document ${table.documentId}${sqlName ? `, SQL name ${sqlName}` : ""}): ` +
    `${table.rowCount.toLocaleString("en-US")} rows, ${table.columns.length.toLocaleString("en-US")} columns` +
    (table.codebook ? `, labels from codebook "${table.codebook}"` : ", no codebook: codes are unlabelled, and other tables' labels do not apply") +
    (weight ? `, weight column ${weight.name}` : "") +
    modelLine(table) +
    (table.measures.length
      ? `\nMeasures proposed from its columns (pass as use; check what each counts): ${table.measures.map((item) => `"${item.name}" - ${item.description}`).join("; ")}`
      : "") +
    (data ? linkLines(table, data, options) : "")
  );
}

/**
 * What the table's semantic model says of it, on a line of its own marked as
 * inferred: a model wrote it from the column names and values, and the
 * table's values, not the model, are the facts.
 */
function modelLine(table: DataTable): string {
  const parts = [
    table.description ? `"${table.description}"` : null,
    table.grain ? `one row per ${table.grain}` : null,
    table.timeColumn ? `time column ${table.timeColumn}` : null,
    table.keyColumns.length ? `key ${table.keyColumns.join(", ")}` : null,
  ].filter(Boolean);
  if (parts.length === 0) return "";
  const source = table.modelled ? "inferred from its columns - check against the values" : "from its column names and types";
  return `\nModel of the table (${source}): ${parts.join("; ")}.`;
}

// How many linked documents and entities a table's heading names.
const LISTED_LINKS = 6;

/** The documents of the table's study or subject, and the graph entities its values name. */
function linkLines(table: DataTable, data: DataTables, options: HeadingOptions): string {
  const scope = options.scope ? new Set(options.scope) : null;
  const linked = (data.links.documents.get(table.id) ?? []).filter((id) => !scope || scope.has(id));
  // Entities come from the whole graph; a scoped question names none of them.
  const entities = scope ? [] : (data.links.entities.get(table.id) ?? []);
  if (!linked.length && !entities.length) return "";
  if (!options.names) {
    const counts = [
      linked.length ? `${linked.length} documents of the same study or subject` : null,
      entities.length ? `${entities.length} graph entities its values name` : null,
    ].filter(Boolean);
    return `\nLinked to ${counts.join(" and ")} (findDataColumns names them).`;
  }
  const documents = linked.map((id) => data.documentNames.get(id) ?? id);
  const lines: string[] = [];
  if (documents.length) {
    lines.push(
      `Documents of the same study or subject (${documents.length}): ${documents.slice(0, LISTED_LINKS).join("; ")}${documents.length > LISTED_LINKS ? "; ..." : ""}. Figures they state can be checked against this table.`,
    );
  }
  if (entities.length) {
    lines.push(
      `Graph entities its values or columns name: ${entities.slice(0, LISTED_LINKS).map((entity) => `${entity.name} (${entity.type})`).join("; ")}${entities.length > LISTED_LINKS ? "; ..." : ""}.`,
    );
  }
  return `\n${lines.join("\n")}`;
}

function describeColumn(column: DataColumn, rowCount: number): string {
  const parts = [`${column.name} [${column.role}${column.unit ? `, ${column.unit}` : ""}]`];
  if (column.label) parts.push(column.label);
  // A description the semantic model wrote for a column no codebook explains.
  if (column.description && !column.label && !column.question) parts.push(`(inferred) ${clip(column.description, 160)}`);
  if (column.question && column.question !== column.label) parts.push(`question: ${clip(column.question, 220)}`);
  const { profile } = column;
  parts.push(`answered by ${profile.answered} of ${rowCount} rows`);
  const labels = Object.entries(column.valueLabels);
  if (labels.length > 0) {
    parts.push(`codes: ${labels.slice(0, 12).map(([code, label]) => `${code} = ${clip(label, 60)}`).join("; ")}${labels.length > 12 ? "; ..." : ""}`);
  } else if (column.type === "number" && profile.numbers > 0) {
    if (profile.distinct <= profile.top.length) {
      const codes = profile.top.map(([value]) => value).sort((a, b) => Number(a) - Number(b));
      parts.push(`values: ${codes.join(", ")}${column.role === "dimension" ? " (no labels)" : ""}`);
    } else {
      parts.push(`min ${round(profile.min ?? 0)}, max ${round(profile.max ?? 0)}, mean ${round(profile.mean ?? 0)}`);
    }
  } else if (column.type === "text" && profile.answered > 0) {
    const top = profile.top.slice(0, 8).map(([value, count]) => `${clip(value, 40)} (${count})`);
    parts.push(`values: ${top.join("; ")}${profile.distinct > top.length ? `; ... ${profile.distinct} different` : ""}`);
  }
  const spellings = Object.entries(column.profile.spellings);
  if (spellings.length > 0) {
    parts.push(`merged spellings: ${spellings.slice(0, 8).map(([kept, others]) => `${others.map((other) => clip(other, 30)).join(", ")} counted as ${clip(kept, 40)}`).join("; ")}`);
  }
  return parts.join(" | ");
}

// The tools whose results show a document's content or a table's columns: a
// data file read or searched this way shows its description, not its values.
const READING_TOOLS = new Set(["readEachDocument", "searchPassages", "readDocumentEvidence", "findDataColumns"]);

/**
 * The data tables of the documents that reading tools' results show, for a
 * reminder that their numbers are computed rather than read.
 */
export function dataTablesNamed(
  data: DataTables,
  results: readonly { toolName: string; output: unknown }[],
  documentIds?: readonly string[],
  options: { quantitative?: boolean } = {},
): DataTable[] {
  const read = new Set<string>();
  for (const result of results) if (READING_TOOLS.has(result.toolName)) documentsRead(result.output, read);
  const allowed = allowedTables(data, documentIds);
  // A table is named when its own file was read, or - for a question about
  // numbers - a document of its study or subject was.
  return data.tables.filter(
    (table) =>
      allowed.has(table.id) &&
      (read.has(table.documentId) ||
        (options.quantitative === true && (data.links.documents.get(table.id) ?? []).some((id) => read.has(id)))),
  );
}

/** What the agent is reminded of when the documents it read hold data tables. */
export function dataTableReminder(tables: readonly DataTable[], data?: DataTables, documentIds?: readonly string[]): string {
  const listed = tables.map((table) => `- ${tableHeading(table, data, { scope: documentIds }).replace(/^## /, "")}`).join("\n");
  return `The documents read are, or belong with, data tables - raw data of the same study or subject - whose values a reading does not show:
${listed}
When a document read states a figure such a table holds (a sample size, a share, an average), compute it from the table too and give both, each with its source. Compute the figure as the document defines it: find its definition first - a definitions, methodology or base page, or a footnote - and use the item, codes or threshold and base it names, not the nearest-sounding column.
If the question asks for a number they hold - a count, share, average, total or comparison across their rows (respondents, records, samples, transactions) - compute it with queryDataTable, finding its columns with findDataColumns first if you have not. A table's description and codebook give no counts: never say a number cannot be given because they do not state it.`;
}

// ---------------------------------------------------------------------------
// Querying

export const MEASURES = ["count", "share", "mean", "median", "sum", "min", "max", "distribution"] as const;
export type Measure = (typeof MEASURES)[number];
export const FILTER_OPERATIONS = ["in", "not_in", "between", "answered", "unanswered"] as const;
export const PERIODS = ["year", "quarter", "month", "week", "day"] as const;
export type Period = (typeof PERIODS)[number];

export interface DataFilter {
  column: string;
  op: (typeof FILTER_OPERATIONS)[number];
  values?: (string | number)[];
  /** For between: numbers, or ISO dates ("2024", "2024-03", "2024-03-15") for a date column. */
  min?: number | string;
  max?: number | string;
}

export interface DataQuery {
  table: string;
  /** A measure the table's semantic model names, run with this query's filters and groups. */
  use?: string;
  measure?: Measure;
  /** The columns measured; each gets its own result (the options of a grid, say). */
  columns?: string[];
  /** For a share: the values that count (codes or their labels). */
  values?: (string | number)[];
  filters?: DataFilter[];
  groupBy?: string[];
  /** How a date column in groupBy groups its rows. */
  period?: Period;
  /** How many equal ranges a numeric measure column in groupBy is cut into. */
  bins?: number;
  /** Whether rows count with the table's weight column; default yes when it has one. */
  weighted?: boolean;
  /**
   * For a share or distribution: of the rows that answered the column, of
   * those asked its question (that ticked any of its options), or of every row.
   */
  base?: DataBase;
}

export type DataBase = "answered" | "asked" | "all";

export interface DataResultRow {
  group: Record<string, string>;
  column?: string;
  value?: string;
  /** The number computed, or for the earliest or latest date, the date. */
  result: number | string | null;
  /** Whether the result is a share of the rows (0 to 1), shown with its count. */
  share?: boolean;
  /** Rows the result is over, unweighted, and their weighted total. */
  n: number;
  weightedN?: number;
  /** For a share: the rows counted, and their weighted total. */
  count?: number;
  weightedCount?: number;
  /**
   * For a share over fewer rows than its group holds - some rows were not
   * asked the question or skipped it - the same count as a share of every row
   * in the group, and how many rows that is.
   */
  ofAll?: { result: number | null; n: number; weightedN?: number };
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
// A group-by column with more different values than this groups too finely:
// an identifier or free text, or a quantity that wants bins.
const MAX_GROUP_VALUES = 200;
// The values one query may read: its columns times the table's rows.
const MAX_QUERY_VALUES = 20_000_000;
// A distribution lists at most this many values; the rest are summed.
const MAX_DISTRIBUTION_VALUES = 50;
const MAX_BINS = 50;
const ISO_DATE = /^\d{4}(-\d{2}(-\d{2}([T ][\d:.]+(Z|[+-]\d{2}:?\d{2})?)?)?)?$/;

/** Notes about a result, each said once with its count summed over groups. */
class Notes {
  private readonly counts = new Map<string, { count: number; render: (count: number) => string }>();
  private readonly plain = new Set<string>();

  add(text: string): void {
    this.plain.add(text);
  }

  count(key: string, count: number, render: (count: number) => string): void {
    if (count <= 0) return;
    const entry = this.counts.get(key) ?? { count: 0, render };
    entry.count += count;
    this.counts.set(key, entry);
  }

  list(): string[] {
    return [...[...this.counts.values()].map((entry) => entry.render(entry.count)), ...this.plain];
  }
}

/** Evaluate a structured query over the values of the data table columns it uses. */
export async function queryDataTable(
  data: DataTables,
  query: DataQuery,
  documentIds?: readonly string[],
): Promise<DataQueryResult> {
  const allowed = allowedTables(data, documentIds);
  // By its id, its name, or the SQL name findDataColumns also gives it.
  const sqlNames = sqlTableNames(data.tables);
  const table = data.tables.find(
    (candidate) =>
      allowed.has(candidate.id) &&
      (candidate.id === query.table || sameText(candidate.name, query.table) || sqlNames.get(candidate.id) === query.table.trim().toLowerCase()),
  );
  if (!table) {
    throw new DataQueryError(unknownTable(data, allowed, query.table));
  }
  // A call that gives neither a measure nor a named one counts rows: the
  // count is a number the question can use, where a refusal ended data work.
  const counted = !query.use && !query.measure;
  query = withNamedMeasure(table, query);
  const notes = new Notes();
  const column = (name: string) => resolveColumn(table, name);
  const measured = (query.columns ?? []).map(column);
  if (counted) {
    notes.add(`No measure was given, so rows${measured.length ? " that answered each column" : ""} are counted; give measure for a share, mean or distribution.`);
  }
  if (query.measure !== "count" && measured.length === 0) {
    throw malformed(table, `A ${query.measure} needs the columns it measures.`);
  }
  if (query.measure === "share" && !query.values?.length) {
    const unflagged = measured.find((target) => target.role !== "flag");
    if (unflagged) throw malformed(table, `A share of ${unflagged.name} needs the values that count (codes or labels).`);
  }
  const groups = (query.groupBy ?? []).slice(0, MAX_GROUP_BY).map(column);
  for (const target of groups) checkGroupable(target, query);
  const weight = query.weighted === false ? undefined : table.columns.find((candidate) => candidate.role === "weight");
  const filters = (query.filters ?? []).map((filter) => ({ filter, column: column(filter.column), wanted: wantedCodes(column(filter.column), filter.values ?? []) }));
  const wanted = query.measure === "share" && query.values?.length ? wantedCodes(measured[0]!, query.values) : null;
  // A ticked option's base is who was asked its question: the rows that ticked any of its options.
  const askedBy = new Map(
    measured
      .filter(() => query.measure === "share" || query.measure === "distribution")
      // Asked of, or - for a share of every row - to say alongside it.
      .filter((target) => (query.base ?? defaultBase(table, target)) === "asked" || (query.base === "all" && target.role === "flag" && questionOptions(table, target).length > 1))
      .map((target) => [target.id, questionOptions(table, target)]),
  );
  const used = [
    ...new Map(
      [...measured, ...groups, ...filters.map((item) => item.column), ...(weight ? [weight] : []), ...[...askedBy.values()].flat()].map((target) => [
        target.id,
        target,
      ]),
    ).values(),
  ];
  if (used.length * table.rowCount > MAX_QUERY_VALUES) {
    throw new DataQueryError(
      `This query would read ${used.length} columns of ${table.rowCount.toLocaleString("en-US")} rows; ask for fewer columns at once.`,
    );
  }
  const loaded = await data.values.load(used, table.rowCount);
  const valuesOf = (target: DataColumn) => loaded.get(target.id)!;
  const rowWeight = (row: number) => {
    if (!weight) return 1;
    const value = valuesOf(weight)[row];
    return typeof value === "number" && Number.isFinite(value) ? value : 0;
  };
  // Values a filter or share names that no row holds: said, not silently matched by nothing.
  for (const { column: target, wanted: codes } of [...filters, ...(wanted ? [{ column: measured[0]!, wanted }] : [])]) {
    const present = new Set(valuesOf(target).map((value) => matchKey(value)));
    const absent = codes.filter((item) => !present.has(item));
    if (absent.length > 0) notes.add(`${target.name}: no row has ${absent.map((item) => labelled(target, item)).join(", ")}.`);
  }
  // The rows every filter keeps.
  const kept: number[] = [];
  for (let row = 0; row < table.rowCount; row += 1) {
    if (filters.every((item) => passes(item.filter, item.column, item.wanted, valuesOf(item.column)[row] ?? null))) kept.push(row);
  }
  // Rows by group, a row without a value for a group column in none.
  const binning = groups.map((target) => groupKeyer(target, query));
  const grouped = new Map<string, { group: Record<string, string>; order: (string | number)[]; rows: number[] }>();
  let ungrouped = 0;
  for (const row of kept) {
    const keys = groups.map((target, index) => binning[index]!(valuesOf(target)[row] ?? null));
    if (keys.some((key) => key === null)) {
      ungrouped += 1;
      continue;
    }
    const id = keys.map((key) => key!.id).join("\u0000");
    let entry = grouped.get(id);
    if (!entry) {
      if (grouped.size >= MAX_GROUP_VALUES) {
        throw new DataQueryError(`Grouping by ${groups.map((target) => target.name).join(" and ")} gives more than ${MAX_GROUP_VALUES} groups; group by fewer or coarser columns.`);
      }
      entry = {
        group: Object.fromEntries(groups.map((target, index) => [target.name, keys[index]!.label])),
        order: keys.map((key) => key!.order),
        rows: [],
      };
      grouped.set(id, entry);
    }
    entry.rows.push(row);
  }
  if (ungrouped > 0) notes.add(`${ungrouped} rows have no value for ${groups.map((target) => target.name).join(" or ")} and are in no group.`);
  if (groups.length === 0) grouped.set("", { group: {}, order: [], rows: kept });
  if (kept.length === 0) notes.add("No row passes the filters.");
  const results: DataResultRow[] = [];
  const ordered = [...grouped.values()].sort((a, b) => compareOrders(a.order, b.order));
  for (const { group, rows } of ordered) {
    if (query.measure === "count") {
      if (measured.length === 0) {
        results.push({ group, result: sum(rows.map(rowWeight)), n: rows.length, ...(weight ? { weightedN: sum(rows.map(rowWeight)) } : {}) });
      }
      for (const target of measured) {
        const values = valuesOf(target);
        const answered = rows.filter((row) => values[row] !== null);
        results.push({ group, column: target.name, result: sum(answered.map(rowWeight)), n: answered.length, ...(weight ? { weightedN: sum(answered.map(rowWeight)) } : {}) });
      }
      continue;
    }
    for (const target of measured) {
      const options = askedBy.get(target.id);
      const asked = options ? rows.filter((row) => options.some((option) => valuesOf(option)[row] !== null)) : null;
      results.push(
        ...measure(query, table, target, valuesOf(target), wanted, rows, asked, group, target === weight ? () => 1 : rowWeight, weight !== undefined && target !== weight, notes),
      );
    }
  }
  const listed = results.length > MAX_RESULT_ROWS ? results.slice(0, MAX_RESULT_ROWS) : results;
  if (results.length > MAX_RESULT_ROWS) notes.add(`Showing ${MAX_RESULT_ROWS} of ${results.length} results; narrow the query for the rest.`);
  if (weight && measured.includes(weight)) notes.add(`${weight.name} is the weight column; it is not weighted by itself.`);
  return { table, definition: definition(table, query, measured, groups, filters, weight), rows: listed, notes: notes.list() };
}

/**
 * A query that names one of its table's measures, as that measure with the
 * query's own filters added and its groups, base and weighting kept.
 */
function withNamedMeasure(table: DataTable, query: DataQuery): DataQuery & { measure: Measure } {
  if (!query.use) return { ...query, measure: query.measure ?? "count" };
  const named = table.measures.find((item) => sameText(item.name, query.use!));
  if (!named) {
    const known = table.measures.map((item) => `"${item.name}"`).join(", ");
    throw malformed(table, `Table "${table.name}" names no measure "${clip(query.use, 80)}".${known ? ` It names ${known}.` : ""} To compute anything else, give measure instead of use.`);
  }
  if (query.measure && query.measure !== named.measure) {
    throw malformed(table, `"${named.name}" is a ${named.measure}; ask for a ${query.measure} without use, or use it as it is.`);
  }
  if (query.columns?.length && named.measure === "share" && named.values?.length && !query.values?.length) {
    throw malformed(table, `"${named.name}" counts values of ${named.columns.join(", ")}; to share other columns, give the values that count without use.`);
  }
  // A filter the query gives on a column replaces the measure's filter on it.
  const own = new Set((query.filters ?? []).map((filter) => filter.column.toLowerCase()));
  return {
    ...query,
    measure: named.measure,
    columns: query.columns?.length ? query.columns : named.columns,
    values: query.values?.length ? query.values : named.values,
    filters: [...(named.filters ?? []).filter((filter) => !own.has(filter.column.toLowerCase())), ...(query.filters ?? [])],
    base: query.base ?? named.base,
  };
}

/**
 * A call refused for its form, with what a valid call on its table looks
 * like: a model shown only what was wrong tends to give up on the data and
 * answer from reports instead, where one shown a call it can copy retries.
 */
function malformed(table: DataTable, message: string): DataQueryError {
  return new DataQueryError(`${message} ${callHelp(table)}`);
}

/** An example call on a table, built from its own columns, with what each field takes. */
function callHelp(table: DataTable): string {
  const by =
    table.columns.find((column) => column.name === table.timeColumn) ??
    table.columns.find((column) => column.role === "dimension" && column.profile.distinct <= MAX_GROUP_VALUES);
  const measured =
    table.columns.find((column) => column !== by && column.role === "dimension" && Object.keys(column.valueLabels).length > 0) ??
    table.columns.find((column) => column !== by && (column.role === "dimension" || column.role === "flag" || column.role === "measure"));
  const example = {
    table: table.id,
    measure: !measured ? "count" : measured.role === "measure" ? "mean" : "distribution",
    ...(measured ? { columns: [measured.name] } : {}),
    ...(by ? { groupBy: [by.name] } : {}),
  };
  const named = table.measures.length ? ` Or run a measure the table names with use: ${table.measures.slice(0, 6).map((item) => `"${item.name}"`).join(", ")}.` : "";
  return (
    `A valid call: ${JSON.stringify(example)}. measure is one of ${MEASURES.join(", ")} (a share also takes values, the codes that count; without a measure rows are counted); ` +
    `columns, groupBy and filters name this table's columns as findDataColumns with tableId "${table.id}" lists them.${named}`
  );
}

/** Why a query's table is not found, with the tables it could have named. */
function unknownTable(data: DataTables, allowed: ReadonlySet<string>, given: string): string {
  const tables = data.tables.filter((table) => allowed.has(table.id));
  const refused = `No data table "${clip(given, 80)}" here`;
  if (tables.length === 0) return `${refused}, and none in this question's scope.`;
  const listed = tables.slice(0, 8).map((table) => `${table.id} ("${table.name}")`).join("; ");
  return (
    `${refused}: table takes a table's id or name, not a description of what to compute. Tables here: ${listed}${tables.length > 8 ? "; ..." : ""}. ` +
    (tables.length === 1 ? callHelp(tables[0]!) : `A call looks like {"table":"<id>","measure":"distribution","columns":["<column>"],"groupBy":["<column>"]}; findDataColumns lists a table's columns.`)
  );
}

/** Whether rows can be grouped by a column: by categories, a date's periods, or a quantity's ranges. */
function checkGroupable(target: DataColumn, query: DataQuery): void {
  if (target.type === "date" || (query.bins && target.type === "number")) return;
  if (target.role === "identifier" || target.role === "text" || target.profile.distinct > MAX_GROUP_VALUES) {
    const hint = target.type === "number" ? " Pass bins to group by ranges of it." : "";
    throw new DataQueryError(
      `${target.name} has ${target.profile.distinct} different values, too many to group by.${hint}`,
    );
  }
}

interface GroupKey {
  /** What tells the group apart: the value's code ("007" is not "7"). */
  id: string;
  label: string;
  order: string | number;
}

/** How a group-by column turns a row's value into its group, null for none. */
function groupKeyer(target: DataColumn, query: DataQuery): (value: DataValue) => GroupKey | null {
  if (target.type === "date") {
    const period = query.period ?? "month";
    return (value) => {
      const key = typeof value === "string" && ISO_DATE.test(value) ? periodOf(value, period) : null;
      return key ? { id: key, label: key, order: key } : null;
    };
  }
  if (query.bins && target.type === "number" && target.profile.min !== null && target.profile.max !== null) {
    const bins = Math.min(Math.max(Math.round(query.bins), 1), MAX_BINS);
    const low = target.profile.min;
    const width = (target.profile.max - low) / bins || 1;
    return (value) => {
      const number = numeric(value);
      if (number === null) return null;
      const index = Math.min(Math.floor((number - low) / width), bins - 1);
      const from = low + index * width;
      const to = index === bins - 1 ? target.profile.max! : from + width;
      return { id: String(index), label: `${round(from)} to ${index === bins - 1 ? "" : "under "}${round(to)}`, order: index };
    };
  }
  return (value) =>
    value === null ? null : { id: matchKey(value), label: labelled(target, value), order: numeric(value) ?? matchKey(value) };
}

/** A date's period: "2024", "2024-Q1", "2024-03", "2024-W09" or "2024-03-15". */
function periodOf(value: string, period: Period): string | null {
  const [year, month, day] = [value.slice(0, 4), value.slice(5, 7), value.slice(8, 10)];
  if (period === "year") return year;
  if (!month) return null;
  if (period === "quarter") return `${year}-Q${Math.floor((Number(month) - 1) / 3) + 1}`;
  if (period === "month") return `${year}-${month}`;
  if (!day) return null;
  if (period === "day") return `${year}-${month}-${day}`;
  // The ISO week: the week of the year's first Thursday is week 1.
  const date = new Date(Date.UTC(Number(year), Number(month) - 1, Number(day)));
  const weekday = date.getUTCDay() || 7;
  date.setUTCDate(date.getUTCDate() + 4 - weekday);
  const first = new Date(Date.UTC(date.getUTCFullYear(), 0, 1));
  const week = Math.ceil(((date.getTime() - first.getTime()) / 86_400_000 + 1) / 7);
  return `${date.getUTCFullYear()}-W${String(week).padStart(2, "0")}`;
}

function measure(
  query: DataQuery,
  table: DataTable,
  target: DataColumn,
  values: readonly DataValue[],
  wanted: string[] | null,
  rows: number[],
  asked: number[] | null,
  group: Record<string, string>,
  rowWeight: (row: number) => number,
  weighted: boolean,
  notes: Notes,
): DataResultRow[] {
  const answered = rows.filter((row) => values[row] !== null);
  const total = (subset: number[]) => sum(subset.map(rowWeight));
  const withWeights = (subset: number[]) => (weighted ? { weightedN: round(total(subset)) } : {});
  if (query.measure === "distribution" || query.measure === "share") {
    const base = query.base ?? defaultBase(table, target);
    const over = base === "all" ? rows : base === "asked" ? (asked ?? rows) : answered;
    if (base === "answered") {
      notes.count(
        `unanswered:${target.name}`,
        rows.length - answered.length,
        (count) => `${target.name}: ${count} rows have no value (not asked - routed past the question - or skipped) and are outside the base; each share is over the rows that answered, then over all rows in its group. Report both.`,
      );
    } else if (base === "asked" && asked) {
      notes.count(
        `unasked:${target.question ?? target.name}`,
        rows.length - asked.length,
        (count) => `${count} rows ticked none of the options of ${target.name}'s question (not asked it) and are outside the base; each share is over the rows asked, then over all rows in its group. Report both.`,
      );
    }
    const denominator = total(over);
    // A base smaller than its group - a question routed past some rows -
    // gives a share over the rows that answered; the question may name the whole
    // group, so the share of every row in it is given beside it.
    const everyRow = total(rows);
    const ofAll = (counted: number) =>
      base !== "all" && over.length > 0 && over.length < rows.length
        ? { ofAll: { result: everyRow > 0 ? counted / everyRow : null, n: rows.length, ...(weighted ? { weightedN: round(everyRow) } : {}) } }
        : {};
    if (query.measure === "share") {
      const hit = (value: DataValue) =>
        value !== null && (wanted ? wanted.includes(matchKey(value)) : value !== 0 && value !== "0");
      const yes = over.filter((row) => hit(values[row] ?? null));
      if (base === "all") {
        // A share of every row counts those never asked as not ticking it: the
        // share among those asked (or who answered) is said beside it.
        const flagOnly = target.role === "flag" && !target.profile.zeros;
        const among = asked ?? (flagOnly ? null : answered);
        if (among && among.length < rows.length && among.length > 0) {
          const hits = among.filter((row) => hit(values[row] ?? null));
          const whom = asked ? "were asked its question (ticked any option)" : "answered it";
          const where = Object.entries(group).map(([key, value]) => `${key} = ${value}`).join(", ");
          const share = total(among) > 0 ? total(hits) / total(among) : 0;
          notes.add(
            `${where ? `${where}: ` : ""}${target.name} over all ${rows.length} rows counts ${rows.length - among.length} rows not asked as not ticking it; of the ${among.length} that ${whom}, ${round(share * 100)}% (${hits.length}). The question's own base is those asked.`,
          );
        }
      }
      return [
        {
          group,
          column: target.name,
          ...(wanted ? { value: wanted.map((item) => labelled(target, item)).join(" or ") } : {}),
          result: denominator > 0 ? total(yes) / denominator : null,
          share: true,
          count: yes.length,
          n: over.length,
          ...(weighted ? { weightedCount: round(total(yes)), weightedN: round(denominator) } : {}),
          ...ofAll(total(yes)),
        },
      ];
    }
    const totals = new Map<string, { value: DataValue; weight: number; count: number; order: string | number }>();
    for (const row of over) {
      const value = values[row] ?? null;
      const key = value === null ? "\u0000blank" : matchKey(value);
      const entry = totals.get(key) ?? { value, weight: 0, count: 0, order: numeric(value) ?? key };
      entry.weight += rowWeight(row);
      entry.count += 1;
      totals.set(key, entry);
    }
    const sorted = [...totals.values()].sort((a, b) => b.weight - a.weight);
    const shown = sorted.slice(0, MAX_DISTRIBUTION_VALUES);
    const rest = sorted.slice(MAX_DISTRIBUTION_VALUES);
    if (rest.length > 0) {
      shown.push({
        value: `${rest.length} other values`,
        weight: sum(rest.map((entry) => entry.weight)),
        count: sum(rest.map((entry) => entry.count)),
        order: "",
      });
    }
    return shown.map((entry) => ({
      group,
      column: target.name,
      value: entry.value === null ? "(no value)" : rest.length > 0 && entry === shown.at(-1) ? String(entry.value) : labelled(target, entry.value),
      result: denominator > 0 ? entry.weight / denominator : null,
      share: true,
      count: entry.count,
      n: over.length,
      ...(weighted ? { weightedCount: round(entry.weight), weightedN: round(denominator) } : {}),
      ...ofAll(entry.weight),
    }));
  }
  if (target.type === "date" && (query.measure === "min" || query.measure === "max")) {
    const dates = answered.map((row) => values[row]).filter((value): value is string => typeof value === "string" && ISO_DATE.test(value)).sort();
    return [{ group, column: target.name, result: (query.measure === "min" ? dates[0] : dates.at(-1)) ?? null, n: dates.length }];
  }
  const numericRows = answered.filter((row) => numeric(values[row] ?? null) !== null);
  notes.count(`text:${target.name}`, answered.length - numericRows.length, (count) => `${target.name}: ${count} values that are not numbers are left out.`);
  // Weighted, a row of no weight counts for nothing - not for a minimum either.
  const numbers = weighted ? numericRows.filter((row) => rowWeight(row) > 0) : numericRows;
  if (weighted && numbers.length === 0 && numericRows.length > 0) {
    notes.add(`${target.name}: the rows with values have no weight, so nothing is weighted.`);
  }
  const measuredValues = numbers.map((row) => numeric(values[row] ?? null)!);
  const weights = numbers.map(rowWeight);
  const weightTotal = sum(weights);
  let result: number | null = null;
  if (measuredValues.length > 0) {
    if (query.measure === "mean") {
      result = sum(measuredValues.map((value, index) => value * weights[index]!)) / weightTotal;
    } else if (query.measure === "sum") {
      result = sum(measuredValues.map((value, index) => value * weights[index]!));
    } else if (query.measure === "min") {
      result = measuredValues.reduce((low, value) => Math.min(low, value), Infinity);
    } else if (query.measure === "max") {
      result = measuredValues.reduce((high, value) => Math.max(high, value), -Infinity);
    } else if (query.measure === "median") {
      result = weightedMedian(measuredValues, weights);
    }
  }
  return [{ group, column: target.name, result, n: measuredValues.length, ...withWeights(numbers) }];
}

/**
 * Whom a share or distribution is of when the query does not say. A ticked
 * option recorded as 1 or blank is, alone, a share of every row, a blank
 * being an option not ticked; as one option of a question (its columns share
 * the question), a share of those asked it - the rows that ticked any of its
 * options - since a question not everyone was asked leaves all its options
 * blank. One that also records 0 marks who was asked and did not tick it, so
 * its blanks were not asked, and like any other answer it is a share of those
 * who answered.
 */
function defaultBase(table: DataTable, column: DataColumn): DataBase {
  if (column.role !== "flag" || column.profile.zeros) return "answered";
  return questionOptions(table, column).length > 1 ? "asked" : "all";
}

/** The options of a ticked option's question: the table's flags that share its question. */
function questionOptions(table: DataTable, column: DataColumn): DataColumn[] {
  const question = column.question?.trim();
  if (!question) return [column];
  return table.columns.filter((candidate) => candidate.role === "flag" && candidate.question?.trim() === question);
}

function passes(filter: DataFilter, column: DataColumn, wanted: string[], value: DataValue): boolean {
  switch (filter.op) {
    case "answered":
      return value !== null;
    case "unanswered":
      return value === null;
    case "between":
      return between(filter, column, value);
    case "in":
    case "not_in": {
      const inside = value !== null && wanted.includes(matchKey(value));
      return filter.op === "in" ? inside : value !== null && !inside;
    }
  }
}

function between(filter: DataFilter, column: DataColumn, value: DataValue): boolean {
  const isoBound = (bound: number | string | undefined) => typeof bound === "string" && ISO_DATE.test(bound.trim());
  if (column.type === "date" || (column.type !== "number" && (isoBound(filter.min) || isoBound(filter.max)))) {
    // ISO dates compare as text, each bound at its own precision: "2024-03" holds every day of March.
    if (typeof value !== "string") return false;
    const low = filter.min === undefined ? undefined : String(filter.min);
    const high = filter.max === undefined ? undefined : String(filter.max);
    return (low === undefined || value.slice(0, low.length) >= low) && (high === undefined || value.slice(0, high.length) <= high);
  }
  const number = numeric(value);
  if (number === null) return false;
  return (filter.min === undefined || number >= Number(filter.min)) && (filter.max === undefined || number <= Number(filter.max));
}

function resolveColumn(table: DataTable, name: string): DataColumn {
  const found =
    table.columns.find((column) => column.name === name) ??
    table.columns.find((column) => sameText(column.name, name)) ??
    table.columns.find((column) => column.label !== null && sameText(column.label, name));
  if (!found) {
    throw malformed(table, `Table "${table.name}" has no column "${clip(name, 80)}".`);
  }
  return found;
}

/**
 * The values a query names as the codes they match: a code as given, or the
 * code whose label it is. A labelled column refuses a value that is neither a
 * code nor one label, listing what it holds, rather than match nothing.
 */
function wantedCodes(column: DataColumn, values: readonly (string | number)[]): string[] {
  const labels = Object.entries(column.valueLabels);
  // A spelling ingestion merged ("Germany" where rows were merged into "DE")
  // names the value it was merged into.
  const merged = new Map(
    Object.entries(column.profile.spellings).flatMap(([kept, others]) => others.map((other) => [matchKey(other), matchKey(kept)] as const)),
  );
  return values.map((value) => {
    const given = merged.get(matchKey(value)) ?? matchKey(value);
    // A code is taken as given, labelled or not: a "don't know" code a
    // codebook leaves out is still a value rows can hold.
    if (labels.length === 0 || numeric(typeof value === "number" ? value : String(value)) !== null) return given;
    if (labels.some(([key]) => matchKey(key) === given)) return given;
    const exact = labels.filter(([, label]) => sameText(label, String(value)));
    if (exact.length === 1) return matchKey(exact[0]![0]);
    const partial = labels.filter(([, label]) => label.toLowerCase().includes(String(value).toLowerCase().trim()));
    if (partial.length === 1) return matchKey(partial[0]![0]);
    const offered = labels.slice(0, 20).map(([key, label]) => `${key} = ${label}`).join("; ");
    throw new DataQueryError(
      `${column.name} has no single code for "${value}"${partial.length > 1 ? ` (it matches ${partial.length} labels)` : ""}. Its codes: ${offered}${labels.length > 20 ? "; ..." : ""}.`,
    );
  });
}

function labelled(column: DataColumn, value: DataValue | string): string {
  if (value === null) return "";
  const given = matchKey(value);
  const key = Object.keys(column.valueLabels).find((candidate) => matchKey(candidate) === given);
  return key !== undefined ? `${column.valueLabels[key]} (${key})` : code(value);
}

function definition(
  table: DataTable,
  query: DataQuery,
  measured: DataColumn[],
  groups: DataColumn[],
  filters: { filter: DataFilter; column: DataColumn; wanted: string[] }[],
  weight: DataColumn | undefined,
): string {
  const named = (column: DataColumn) => (column.label ? `${column.name} (${column.label})` : column.name);
  const parts = [`${query.measure}${measured.length ? ` of ${measured.map(named).join(", ")}` : " of rows"}`];
  if (query.measure === "share" && query.values?.length && measured[0]) {
    parts.push(`counting ${wantedCodes(measured[0], query.values).map((value) => labelled(measured[0]!, value)).join(" or ")}`);
  }
  if (query.measure === "share" || query.measure === "distribution") {
    const bases = new Set(measured.map((column) => query.base ?? defaultBase(table, column)));
    const said = { all: "all rows", asked: "rows asked the question (any option ticked)", answered: "rows that answered" } as const;
    parts.push(`base: ${[...bases].map((base) => said[base]).join(" or ")}`);
  }
  if (filters.length > 0) {
    parts.push(
      "where " +
        filters
          .map(({ filter, column, wanted }) => {
            if (filter.op === "between") return `${column.name} between ${filter.min ?? "-inf"} and ${filter.max ?? "inf"}`;
            if (filter.op === "answered" || filter.op === "unanswered") return `${column.name} ${filter.op}`;
            const values = wanted.map((value) => labelled(column, value)).join(", ");
            return `${column.name} ${filter.op === "in" ? "is" : "is not"} ${values}`;
          })
          .join(" and "),
    );
  }
  if (groups.length > 0) {
    const by = groups.map((column) =>
      column.type === "date" ? `${named(column)} by ${query.period ?? "month"}` : query.bins && column.type === "number" ? `${named(column)} in ${query.bins} ranges` : named(column),
    );
    parts.push(`by ${by.join(" and ")}`);
  }
  parts.push(weight ? `weighted by ${weight.name} (the table's weight column; weighted: false for unweighted)` : "unweighted");
  const file = table.documentName ? ` in ${table.documentName}` : "";
  const proposed = query.use ? `measure "${query.use}" (proposed from the columns), as ` : "";
  return `Data table "${table.name}"${file} (${table.rowCount} rows): ${proposed}${parts.join("; ")}.`;
}

// The text of a result a citation quotes, at most.
const CITED_CHARACTERS = 4_000;

/** The result as the model reads it: the definition, then one line per result. */
export function renderDataResult(result: DataQueryResult): string {
  const percent = (value: number) => `${round(value * 100)}%`;
  const lines = result.rows.map((row) => {
    const group = Object.entries(row.group).map(([name, value]) => `${name} = ${value}`).join(", ");
    const subject = [group, row.column, row.value].filter(Boolean).join(" | ");
    let shown: string;
    const all = row.ofAll;
    const ofAll =
      all && all.result !== null
        ? `; ${percent(all.result)} of all ${all.weightedN !== undefined ? `weighted ${round(all.weightedN)}, ${all.n} rows` : all.n}`
        : "";
    if (row.result === null) shown = "no values";
    else if (typeof row.result === "string") shown = `${row.result} (n = ${row.n})`;
    else if (row.share && row.weightedN !== undefined) shown = `${percent(row.result)} (weighted ${round(row.weightedCount ?? 0)} of ${round(row.weightedN)}; ${row.count ?? "?"} of n = ${row.n} rows${ofAll})`;
    else if (row.share) shown = `${percent(row.result)} (${row.count ?? "?"} of n = ${row.n}${ofAll})`;
    else shown = `${round(row.result)} (n = ${row.n}${row.weightedN !== undefined ? `, weighted n = ${round(row.weightedN)}` : ""})`;
    return `- ${subject || "all rows"}: ${shown}`;
  });
  return [result.definition, ...lines, ...result.notes.map((note) => `Note: ${note}`)].join("\n");
}

/** A rendered result as a citation quotes it: its start, when it is long. */
export function citedDataResult(text: string): string {
  return text.length <= CITED_CHARACTERS ? text : `${text.slice(0, CITED_CHARACTERS - 1).trimEnd()}…`;
}

// ---------------------------------------------------------------------------
// Helpers

/**
 * A value as a codebook writes it: 1.0 is "1", and a numeric text is the
 * number it writes - unless it starts with a 0 that carries meaning, as
 * "007" or a postcode's does.
 */
function code(value: DataValue | string | number): string {
  if (value === null) return "";
  if (typeof value === "number") return String(value);
  const trimmed = value.trim();
  if (/^[+-]?0\d/.test(trimmed)) return trimmed;
  const number = Number(trimmed);
  return trimmed !== "" && Number.isFinite(number) && /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(trimmed)
    ? code(number)
    : trimmed;
}

/** A value's code and its number, read as every data table query reads them. */
export { code as valueCode, numeric as valueNumber };

/** A value as values are compared: its code, without regard to case. */
function matchKey(value: DataValue | string | number): string {
  return code(value).toLowerCase();
}

/** A value as a number: a number, or a text that writes one. */
function numeric(value: DataValue): number | null {
  if (typeof value === "number") return Number.isFinite(value) ? value : null;
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  if (!/^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/.test(trimmed)) return null;
  return Number(trimmed);
}

/**
 * The weighted median: the value at which half the weight lies below. When
 * the weight splits exactly between two values, their midpoint, as the
 * median of an even count of equal weights is.
 */
function weightedMedian(values: number[], weights: number[]): number | null {
  const order = values.map((value, index) => ({ value, weight: weights[index]! })).filter((item) => item.weight > 0).sort((a, b) => a.value - b.value);
  const total = sum(order.map((item) => item.weight));
  if (total <= 0) return null;
  let running = 0;
  for (const [index, item] of order.entries()) {
    running += item.weight;
    if (Math.abs(running - total / 2) < 1e-9 * total && index + 1 < order.length) {
      return (item.value + order[index + 1]!.value) / 2;
    }
    if (running > total / 2) return item.value;
  }
  return order.at(-1)?.value ?? null;
}

/** Groups in the order of their values: numbers as numbers, text as text. */
function compareOrders(a: readonly (string | number)[], b: readonly (string | number)[]): number {
  for (let index = 0; index < Math.max(a.length, b.length); index += 1) {
    const left = a[index];
    const right = b[index];
    if (left === right) continue;
    if (typeof left === "number" && typeof right === "number") return left - right;
    return String(left).localeCompare(String(right), "en", { numeric: true });
  }
  return 0;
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
    spellings: spellingsOf(profile.spellings),
  };
}

function spellingsOf(value: unknown): Record<string, string[]> {
  if (!value || typeof value !== "object" || Array.isArray(value)) return {};
  return Object.fromEntries(
    Object.entries(value as Record<string, unknown>)
      .filter((entry): entry is [string, unknown[]] => Array.isArray(entry[1]))
      .map(([kept, others]) => [kept, others.map(String)]),
  );
}

function jsonStrings(value: unknown): string[] {
  const parsed = parseJson(value);
  return Array.isArray(parsed) ? parsed.filter((item): item is string => typeof item === "string") : [];
}

function jsonMeasures(value: unknown): DataMeasure[] {
  const parsed = parseJson(value);
  if (!Array.isArray(parsed)) return [];
  return parsed.filter(
    (item): item is DataMeasure =>
      Boolean(item) && typeof item === "object" && typeof item.name === "string" && MEASURES.includes(item.measure),
  );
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

import type { GraphDataset } from "./protocol/schema";

/** The layout blocks that hold structure a passage's text only renders. */
export const STRUCTURED_BLOCK_KINDS = ["table", "chart", "figure"] as const;
export type StructuredBlockKind = (typeof STRUCTURED_BLOCK_KINDS)[number];

/** The columns of the blocks table retrieval reads: its text is already in the chunks. */
export const STRUCTURED_BLOCK_COLUMNS = ["id", "file_id", "page_number", "kind", "metadata"] as const;

/**
 * What retrieval knows about a graph beyond the rows of its dataset.
 *
 * It is kept beside the dataset rather than on it, because a `GraphDataset`
 * is what the console sends to the browser and caches by row count: neither
 * should carry a run's table blocks or learn where its chunk vectors are.
 * Only a graph loaded for retrieval has one.
 */
export interface RetrievalSource {
  /** Where the graph's artifact files are, so its chunk vectors can be read when a search needs them. */
  directory: string | null;
  /** The run's table, chart and figure blocks, each with its `metadata` JSON as written. */
  blocks: readonly Record<string, unknown>[];
}

// Keyed by the dataset object, so a source lives exactly as long as the
// cached graph it describes and leaves with it.
const sources = new WeakMap<GraphDataset, RetrievalSource>();

export function attachRetrievalSource(dataset: GraphDataset, source: RetrievalSource): void {
  sources.set(dataset, source);
}

export function retrievalSource(dataset: GraphDataset): RetrievalSource | undefined {
  return sources.get(dataset);
}

export function isStructuredBlockKind(kind: unknown): kind is StructuredBlockKind {
  return typeof kind === "string" && (STRUCTURED_BLOCK_KINDS as readonly string[]).includes(kind);
}

/**
 * A block's structure as its parser kept it: `{table: {...}}` for a table,
 * `{chart: {...}}` for a chart (see the Python package's `domain/tables.py`).
 * Null when the metadata is absent or not an object.
 */
export function blockStructure(block: Record<string, unknown>): Record<string, unknown> | null {
  const raw = block.metadata;
  let value: unknown = raw;
  if (typeof raw === "string") {
    try {
      value = JSON.parse(raw) as unknown;
    } catch {
      return null;
    }
  }
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : null;
}

/**
 * A passage search by meaning that a runtime runs itself - Cortex Search over a
 * graph's chunk table, inside Snowflake - in place of embedding the question
 * and ranking chunk vectors in memory. It returns chunk ids, best first.
 */
export type ExternalSearch = (
  query: string,
  options: { limit: number; documentIds?: readonly string[]; abortSignal?: AbortSignal },
) => Promise<string[]>;

const externalSearches = new WeakMap<GraphDataset, ExternalSearch>();

export function attachExternalSearch(dataset: GraphDataset, search: ExternalSearch): void {
  externalSearches.set(dataset, search);
}

export function externalSearch(dataset: GraphDataset): ExternalSearch | undefined {
  return externalSearches.get(dataset);
}

/**
 * A stored segment of one data column's values: the column, the row it starts
 * at, and its values as a JSON array (`null` for a blank).
 */
export interface DataValueSegment {
  columnId: string;
  rowStart: number;
  valuesJson: string;
}

/** Where a runtime reads the stored values of a graph's data columns. */
export interface DataValueSource {
  /** Every stored segment of the named columns, in any order. */
  segments(columnIds: readonly string[]): Promise<DataValueSegment[]>;
}

/**
 * The rows of a graph's data tables and their columns (`data_tables` and
 * `data_columns`), as a runtime read them, and where their values are read
 * from, for questions answered by aggregating them (ask/data-tables.ts). The
 * values stay where they are stored until a question needs their columns.
 */
export interface DataTableRows {
  tables: readonly Record<string, unknown>[];
  columns: readonly Record<string, unknown>[];
  values: DataValueSource;
}

const dataTables = new WeakMap<GraphDataset, DataTableRows>();

export function attachDataTableRows(dataset: GraphDataset, rows: DataTableRows): void {
  if (rows.tables.length > 0) dataTables.set(dataset, rows);
}

export function dataTableRows(dataset: GraphDataset): DataTableRows | undefined {
  return dataTables.get(dataset);
}

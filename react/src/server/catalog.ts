import { mkdir, readdir, readFile, realpath, rename, stat, writeFile } from "node:fs/promises";
import path from "node:path";
import { randomUUID } from "node:crypto";
import { existsSync } from "node:fs";
import { validateGraphName, type IngestionRequest, type RunSnapshot, type StorageKind } from "./protocol/schema";
import { assertSafeId } from "./confine";

/**
 * Runs the catalog does not list: revision attempts the planner refused,
 * which it may already have recorded as cancelled rows. They are not
 * versions of their graph. (Removing a graph is a delete, not a hiding.)
 */
const WITHDRAWN_RUNS_FILE = "withdrawn-runs.json";
const GRAPH_NAMES_FILE = "graph-names.json";
const graphNameQueues = new Map<string, Promise<void>>();

/**
 * Process-wide catalog state, on `globalThis` because Next may bundle the
 * routes that read and write the catalog apart: a counter that moves whenever
 * what a run list shows changes, and the parsed files a scan reads, keyed by
 * what `stat` says about them.
 */
const shared = globalThis as typeof globalThis & {
  flakegraphCatalog?: { generation: number; parsed: Map<string, { stamp: string; value: unknown }> };
};
function catalogState() {
  shared.flakegraphCatalog ??= { generation: 0, parsed: new Map() };
  return shared.flakegraphCatalog;
}
/** Parsed files kept for scans; a catalog holds a few thousand runs. */
const PARSED_FILES_KEPT = 20_000;

/** Moves whenever a run, a graph's name or the withdrawn list changes: anything a run list shows. */
export function catalogGeneration(): number {
  return catalogState().generation;
}

/** Say that the catalog changed, so a cached run list is read again. */
export function catalogChanged(): void {
  catalogState().generation += 1;
}

/** Serialize the complete shared name-map update, including graph deletion. */
export async function changeGraphNames(stateRoot: string, change: (names: Record<string, string>) => void): Promise<void> {
  await mkdir(stateRoot, { recursive: true });
  const file = path.join(await realpath(stateRoot), GRAPH_NAMES_FILE);
  const next = (graphNameQueues.get(file) ?? Promise.resolve()).catch(() => undefined).then(async () => {
    const names = await readGraphNames(stateRoot);
    change(names);
    await atomicWriteJson(file, names);
    catalogChanged();
  });
  graphNameQueues.set(file, next);
  try { await next; } finally {
    if (graphNameQueues.get(file) === next) graphNameQueues.delete(file);
  }
}

export interface CatalogRecord {
  runId: string;
  graphId: string;
  graphName?: string | null;
  status: string;
  runtime: string;
  startedAt?: string | null;
  updatedAt?: string | null;
  outputPath?: string | null;
  configPath?: string | null;
  storageKind?: StorageKind | null;
  storageLocation?: string | null;
  error?: string | null;
  pid?: number | null;
  processBirth?: string | null;
  cancellationRequestedAt?: string | null;
  documentsTotal?: number | null;
  documentsCompleted?: number | null;
  documentsFailed?: number | null;
  sourceKind?: string | null;
  sourcePath?: string | null;
  source?: Record<string, unknown> | null;
  ocrProvider?: string | null;
  llmProvider?: string | null;
  embeddingProvider?: string | null;
  owner?: string | null;
  /** The run this one revised, when it is a new version of that run's graph. */
  baseRunId?: string | null;
  [key: string]: unknown;
}

export function cloneFieldsFromRequest(request: IngestionRequest) {
  const source = request.source as Record<string, unknown>;
  return {
    sourceKind: request.sourceKind,
    sourcePath: String(source.path ?? source.prefix ?? source.stage ?? ""),
    // The whole source, so a bucket or container can be run again as it
    // was named: kind, bucket, prefix, endpoint. Credentials never travel
    // in it - they come from the environment.
    source: { ...source },
    ocrProvider: request.ocr.provider,
    llmProvider: request.llm.provider,
    embeddingProvider: request.embedding.provider,
  };
}

/**
 * Where a run's record, configuration and events live. The id is checked
 * here as well as at the API edge: every runtime names the directory
 * through this one function, so nothing a caller sends can name a
 * directory anywhere else.
 */
export function runDirectory(stateRoot: string, runId: string): string {
  return path.join(stateRoot, "runs", assertSafeId(runId, "runId"));
}

const runRecordQueues = new Map<string, Promise<unknown>>();

/** Fields a live run's progress moves; a change to them alone leaves cached run lists standing. */
const PROGRESS_FIELDS = new Set(["updatedAt", "documentsTotal", "documentsCompleted", "documentsFailed"]);

/**
 * Merge values into a run's record. Writes to one run are applied one at a
 * time, each on the record as the previous one left it, so a status poll
 * cannot write back a record read before a cancel landed; a write that
 * changes nothing leaves the file alone.
 */
export async function writeRunRecord(
  directory: string,
  values: Partial<CatalogRecord> & Record<string, unknown>,
): Promise<CatalogRecord> {
  const file = path.join(path.resolve(directory), "run.json");
  const next = (runRecordQueues.get(file) ?? Promise.resolve()).catch(() => undefined).then(async () => {
    await mkdir(directory, { recursive: true });
    const existed = runRecordExists(directory);
    const current = await readRunRecord(directory);
    const overrides = Object.fromEntries(Object.entries(values).filter(([, value]) => value !== undefined));
    const payload: CatalogRecord = {
      ...current,
      ...overrides,
      runId: String(overrides.runId ?? current.runId ?? path.basename(directory)),
      graphId: String(overrides.graphId ?? current.graphId ?? path.basename(directory)),
      status: String(overrides.status ?? current.status ?? "unknown"),
      runtime: String(overrides.runtime ?? current.runtime ?? "local"),
    };
    if (payload.cancellationRequestedAt) {
      payload.status = "cancelled";
    }
    const changed = Object.keys(payload).filter((key) => JSON.stringify(payload[key]) !== JSON.stringify(current[key]));
    if (existed && changed.length === 0) {
      return payload;
    }
    await atomicWriteJson(file, payload);
    if (!existed || changed.some((key) => !PROGRESS_FIELDS.has(key))) {
      catalogChanged();
    }
    return payload;
  });
  runRecordQueues.set(file, next);
  try {
    return await next;
  } finally {
    if (runRecordQueues.get(file) === next) {
      runRecordQueues.delete(file);
    }
  }
}

export async function readRunRecord(directory: string): Promise<CatalogRecord> {
  const file = path.join(directory, "run.json");
  const value = await readJsonFile<CatalogRecord>(file);
  if (!value) {
    return emptyRecord(path.basename(directory));
  }
  return normalizeRecord(value);
}

export async function listRunRecords(
  stateRoot: string,
  limit = 100,
  options: { includeWithdrawn?: boolean } = {},
): Promise<Array<{ directory: string; record: CatalogRecord }>> {
  const runsRoot = path.join(stateRoot, "runs");
  if (!existsSync(runsRoot)) {
    return [];
  }
  const withdrawn = options.includeWithdrawn ? new Set<string>() : await withdrawnRunIds(stateRoot);
  const entries = await readdir(runsRoot, { withFileTypes: true });
  // A run's directory is named by its id, so withdrawn runs are left out before
  // the list is cut to size rather than taking places in it.
  const directories = entries
    .filter((entry) => entry.isDirectory() && !withdrawn.has(entry.name))
    .map((entry) => path.join(runsRoot, entry.name));
  const withTimes = await Promise.all(
    directories.map(async (directory) => {
      const file = path.join(directory, "run.json");
      try {
        const info = await stat(file);
        return { directory, mtime: info.mtimeMs, stamp: fileStamp(info) };
      } catch {
        return null;
      }
    }),
  );
  return (
    await Promise.all(
      withTimes
        .filter((entry): entry is { directory: string; mtime: number; stamp: string } => entry !== null)
        .sort((left, right) => right.mtime - left.mtime)
        .slice(0, limit)
        .map(async ({ directory, stamp }) => {
          const value = await parsedJson<CatalogRecord>(path.join(directory, "run.json"), stamp);
          // normalizeRecord copies: callers may change the record they are handed.
          return { directory, record: value ? normalizeRecord(value) : emptyRecord(path.basename(directory)) };
        }),
    )
  ).filter((item) => Boolean(item.record.runId) && !withdrawn.has(item.record.runId));
}

function fileStamp(info: { mtimeMs: number; size: number; ino: number }): string {
  return `${info.mtimeMs}:${info.size}:${info.ino}`;
}

/**
 * A JSON file parsed once per version: read again only when `stat` says it
 * changed. Records are replaced by rename, so a new version is a new inode.
 * Callers get the cached value and must not change it.
 */
async function parsedJson<T>(file: string, stamp?: string): Promise<T | null> {
  if (stamp === undefined) {
    try {
      stamp = fileStamp(await stat(file));
    } catch {
      return null;
    }
  }
  const { parsed } = catalogState();
  const cached = parsed.get(file);
  if (cached?.stamp === stamp) {
    return cached.value as T | null;
  }
  const value = await readJsonFile<T>(file);
  if (parsed.size >= PARSED_FILES_KEPT) {
    parsed.clear();
  }
  parsed.set(file, { stamp, value });
  return value;
}

/** A small JSON file read often and rarely changed, such as a graph's run report: parsed once per version. */
export function readJsonFileCached<T>(file: string): Promise<T | null> {
  return parsedJson<T>(file);
}

export async function withdrawnRunIds(stateRoot: string): Promise<Set<string>> {
  const value = await readJsonFile<unknown>(path.join(stateRoot, WITHDRAWN_RUNS_FILE));
  if (!Array.isArray(value)) {
    return new Set();
  }
  return new Set(value.map((item) => String(item)).filter(Boolean));
}

/** Leave a refused revision attempt out of the catalog. */
export async function withdrawRun(stateRoot: string, runId: string): Promise<void> {
  const normalized = normalizeRunIds([runId]);
  await changeWithdrawn(stateRoot, (withdrawn) => normalized.forEach((id) => withdrawn.add(id)));
}

/** Forget withdrawn runs that no longer exist, once their graph is deleted. */
export async function unwithdrawRuns(stateRoot: string, runIds: readonly string[]): Promise<void> {
  if (runIds.length === 0) {
    return;
  }
  const normalized = normalizeRunIds(runIds);
  await changeWithdrawn(stateRoot, (withdrawn) => normalized.forEach((id) => withdrawn.delete(id)));
}

function normalizeRunIds(runIds: readonly string[]): string[] {
  const normalized = [...new Set(runIds.map((runId) => runId.trim()).filter(Boolean))];
  if (normalized.length === 0) {
    throw new Error("run ID must not be empty");
  }
  return normalized;
}

const withdrawnQueues = new Map<string, Promise<unknown>>();

/** One change to the withdrawn list at a time, so concurrent changes cannot lose each other. */
async function changeWithdrawn(stateRoot: string, change: (withdrawn: Set<string>) => void): Promise<void> {
  const file = path.join(stateRoot, WITHDRAWN_RUNS_FILE);
  const next = (withdrawnQueues.get(file) ?? Promise.resolve())
    .catch(() => undefined)
    .then(async () => {
      await mkdir(stateRoot, { recursive: true });
      const withdrawn = await withdrawnRunIds(stateRoot);
      change(withdrawn);
      await atomicWriteJson(file, [...withdrawn].sort());
      catalogChanged();
    });
  withdrawnQueues.set(file, next);
  try {
    await next;
  } finally {
    if (withdrawnQueues.get(file) === next) {
      withdrawnQueues.delete(file);
    }
  }
}

export function runRecordExists(directory: string): boolean {
  return existsSync(path.join(directory, "run.json"));
}

export async function readGraphNames(stateRoot: string): Promise<Record<string, string>> {
  const value = await readJsonFile<Record<string, unknown>>(path.join(stateRoot, GRAPH_NAMES_FILE));
  // Without a prototype, so looking up any graph id finds only a name.
  const names: Record<string, string> = Object.create(null);
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return names;
  }
  for (const [key, item] of Object.entries(value)) {
    if (typeof item === "string") {
      names[key] = item;
    }
  }
  return names;
}

export async function graphName(stateRoot: string, graphId: string): Promise<string | null> {
  const names = await readGraphNames(stateRoot);
  return names[graphId] ?? null;
}

export async function renameGraph(
  stateRoot: string,
  graphId: string,
  displayName: string,
): Promise<string> {
  const normalizedId = graphId.trim();
  if (!normalizedId) {
    throw new Error("graph ID must not be empty");
  }
  const normalizedName = validateGraphName(displayName);
  await mkdir(stateRoot, { recursive: true });
  await changeGraphNames(stateRoot, (names) => { names[normalizedId] = normalizedName; });
  const rows = await listRunRecords(stateRoot, 1_000, { includeWithdrawn: true });
  for (const { directory, record } of rows) {
    if (record.graphId === normalizedId) {
      await writeRunRecord(directory, { graphName: normalizedName });
    }
  }
  return normalizedName;
}

export async function atomicWriteJson(file: string, value: unknown): Promise<void> {
  await mkdir(path.dirname(file), { recursive: true });
  const temporary = path.join(path.dirname(file), `.${path.basename(file)}.${randomUUID()}.tmp`);
  await writeFile(temporary, `${JSON.stringify(value, null, 2)}\n`, "utf8");
  await rename(temporary, file);
}

export async function readJsonFile<T>(file: string): Promise<T | null> {
  try {
    const text = await readFile(file, "utf8");
    return JSON.parse(text) as T;
  } catch {
    return null;
  }
}

export function snapshotFromRecord(
  record: CatalogRecord,
  extras: Partial<RunSnapshot> = {},
): RunSnapshot {
  return {
    runId: record.runId,
    graphId: record.graphId,
    status: record.status,
    startedAt: record.startedAt ?? null,
    updatedAt: record.updatedAt ?? record.startedAt ?? null,
    graphName: (record.graphName as string | null | undefined) ?? extras.graphName ?? null,
    stages: extras.stages ?? [],
    events: extras.events ?? [],
    documentsTotal: record.documentsTotal ?? extras.documentsTotal ?? null,
    documentsCompleted: record.documentsCompleted ?? extras.documentsCompleted ?? 0,
    documentsFailed: record.documentsFailed ?? extras.documentsFailed ?? 0,
    outputPath: record.outputPath ?? null,
    storageKind: record.storageKind ?? "local_files",
    storageLocation: record.storageLocation ?? record.outputPath ?? null,
    warnings: extras.warnings ?? [],
    error: record.error ?? extras.error ?? null,
    listingWarning: extras.listingWarning ?? null,
    raw: {
      ...((extras.raw as Record<string, unknown> | undefined) ?? {}),
      config_path: record.configPath ?? null,
      nodeCount: record.nodeCount ?? (extras.raw as Record<string, unknown> | undefined)?.nodeCount ?? null,
      sourceKind: record.sourceKind ?? null,
      sourcePath: record.sourcePath ?? null,
      source: record.source ?? (extras.raw as Record<string, unknown> | undefined)?.source ?? null,
      ocrProvider: record.ocrProvider ?? null,
      llmProvider: record.llmProvider ?? null,
      embeddingProvider: record.embeddingProvider ?? null,
      owner: record.owner ?? (extras.raw as Record<string, unknown> | undefined)?.owner ?? null,
      baseRunId: record.baseRunId ?? (extras.raw as Record<string, unknown> | undefined)?.baseRunId ?? null,
    },
  };
}

function emptyRecord(runId: string): CatalogRecord {
  return { runId, graphId: runId, status: "unknown", runtime: "local" };
}

function normalizeRecord(value: CatalogRecord): CatalogRecord {
  return {
    ...value,
    graphName: value.graphName ?? null,
    startedAt: value.startedAt ?? null,
    updatedAt: value.updatedAt ?? null,
    outputPath: value.outputPath ?? null,
    configPath: value.configPath ?? null,
    storageKind: value.storageKind ?? "local_files",
    storageLocation: value.storageLocation ?? null,
    error: value.error ?? null,
    pid: value.pid ?? null,
    cancellationRequestedAt: value.cancellationRequestedAt ?? null,
    documentsTotal: value.documentsTotal ?? null,
    documentsCompleted: value.documentsCompleted ?? 0,
    documentsFailed: value.documentsFailed ?? 0,
    sourceKind: value.sourceKind ?? null,
    sourcePath: value.sourcePath ?? null,
    source: value.source ?? null,
    ocrProvider: value.ocrProvider ?? null,
    llmProvider: value.llmProvider ?? null,
    embeddingProvider: value.embeddingProvider ?? null,
    owner: value.owner ?? null,
  };
}

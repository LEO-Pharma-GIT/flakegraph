import type { QueryClient, QueryKey } from "@tanstack/react-query";

/**
 * Cache reconciliation for mutations that answer with what they changed.
 *
 * A mutation captures the revision (TanStack's dataUpdateCount) of each query
 * it will touch before it is sent. When its answer arrives the change is
 * applied only if nothing else wrote that query in between; otherwise, or
 * when a change cannot be projected, the query is invalidated and read again.
 */
export type QueryUpdateOptions = {
  /** Omit for local patches; an explicitly unknown mutation revision cannot be projected. */
  revision?: number;
  /** Preserve existing data and pending reads when a projection cannot be applied. */
  refetch?: boolean;
};
export type QueryCacheUpdate<T> = (current: T) => T | undefined;

/** Capture only settled data; pending reads may reconcile another mutation. */
export const prepareQueryUpdate = <T>(client: QueryClient, key: QueryKey, canUpdate?: (data: T) => boolean) => {
  const state = client.getQueryState<T>(key);
  if (
    state?.data === undefined ||
    state.status === "error" ||
    state.isInvalidated ||
    state.fetchStatus !== "idle" ||
    (canUpdate && !canUpdate(state.data))
  )
    return undefined;
  return state.dataUpdateCount;
};

/**
 * Apply a local change, or reconcile a confirmed mutation against its captured revision.
 * Returning undefined from the update requests a refresh unless refetch is disabled; then
 * existing data stays intact. Resolves true only when cached data was updated without
 * requesting recovery. Never rejects: patch callbacks must not throw.
 */
export const updateQueryCache = async <T>(
  client: QueryClient,
  key: QueryKey,
  update: QueryCacheUpdate<T> | undefined,
  mutation?: QueryUpdateOptions,
) => {
  const filter = { queryKey: key, exact: true };
  const canRefetch = mutation?.refetch !== false;
  if (!mutation || !("revision" in mutation)) {
    if (!update) return false;
    const before = client.getQueryState(key);
    let applied = false;
    let needsRefresh = before?.status === "error" || !!before?.isInvalidated || before?.fetchStatus !== "idle";
    if (before?.fetchStatus !== "idle") {
      if (!canRefetch) return false;
      await client.cancelQueries(filter);
    }
    client.setQueryData<T>(key, (old) => {
      const state = client.getQueryState(key);
      needsRefresh ||= state?.status === "error" || !!state?.isInvalidated || state?.fetchStatus !== "idle";
      if (old === undefined) return undefined;
      const next = update(old);
      applied = next !== undefined;
      needsRefresh ||= next === undefined;
      return next;
    });
    // A local patch must preserve reconciliation of unrelated fields.
    if (needsRefresh && canRefetch) await client.invalidateQueries(filter);
    return applied && !needsRefresh;
  }
  if (!update || mutation.revision === undefined) {
    if (!canRefetch) return false;
    // An initial fetch may contain a snapshot taken before the mutation.
    await client.cancelQueries(filter);
    await client.invalidateQueries(filter);
    return false;
  }
  const wasFetching = client.getQueryState(key)?.fetchStatus !== "idle";
  if (wasFetching && !canRefetch) return false;
  // Another action may depend on this unfinished read for reconciliation.
  if (wasFetching) {
    await client.cancelQueries(filter);
    await client.invalidateQueries(filter);
    return false;
  }
  let applied = false;
  client.setQueryData<T>(key, (old) => {
    const state = client.getQueryState(key);
    // A refetch or another patch may already contain this mutation's changes.
    if (
      old === undefined ||
      !state ||
      state.dataUpdateCount !== mutation.revision ||
      state.status === "error" ||
      state.isInvalidated ||
      state.fetchStatus !== "idle"
    )
      return undefined;
    const next = update(old);
    applied = next !== undefined;
    return next;
  });
  if (!applied && canRefetch) await client.invalidateQueries(filter);
  return applied;
};

/** The settled revision of every cached query under one key prefix, such as each run's runs.get. */
export type QueryFamilySnapshot = { key: QueryKey; revision: number | undefined }[];

/** Members whose settled data `affected` rejects are left out; one with no data yet is kept, to be read again. */
export const prepareQueryFamily = <T>(
  client: QueryClient,
  prefix: QueryKey,
  affected: (data: T) => boolean = () => true,
): QueryFamilySnapshot =>
  client
    .getQueryCache()
    .findAll({ queryKey: prefix })
    .filter((query) => query.state.data === undefined || affected(query.state.data as T))
    .map((query) => ({ key: query.queryKey, revision: prepareQueryUpdate(client, query.queryKey) }));

/** Reconcile each captured member of a family; members the update leaves alone return them unchanged. */
export const updateQueryFamily = <T>(
  client: QueryClient,
  snapshot: QueryFamilySnapshot,
  update: QueryCacheUpdate<T> | undefined,
) => Promise.all(snapshot.map(({ key, revision }) => updateQueryCache(client, key, update, { revision })));

/** Objects merge recursively; arrays and null are absolute replacements. */
export type QueryPatch<T> = T extends readonly unknown[]
  ? T
  : T extends object
    ? { [K in keyof T]?: QueryPatch<T[K]> }
    : T;

/**
 * Sparse changes to a list of records identified by `id`, applied in the
 * order remove, update, upsert, add. An update of an unknown entry, or an add
 * of one already there, means the cache is not what the server changed, so
 * the merge is rejected and the query read again.
 */
export type ListDelta<Entry> = {
  remove?: Partial<Record<keyof Entry, string | number | boolean>>[];
  update?: (Partial<Entry> & { id: string })[];
  /** Replace the entry in place, or append it. */
  upsert?: Entry[];
  add?: Entry[];
};

export type QueryDelta<T> = {
  [K in keyof T]?: NonNullable<T[K]> extends readonly (infer Entry)[]
    ? ListDelta<Entry>
    : NonNullable<T[K]> extends object
      ? QueryDelta<NonNullable<T[K]>>
      : never;
};

/** Merge record changes; undefined when a list change does not fit the cached entries. */
export const mergeQueryChanges = <T extends object>(
  current: T,
  patch: QueryPatch<NoInfer<T>> = {} as QueryPatch<NoInfer<T>>,
  delta: QueryDelta<NoInfer<T>> = {},
): T | undefined => mergeChanges(current, patch as object, delta as object) as T | undefined;

const LIST_OPS = ["remove", "update", "upsert", "add"] as const;

function mergeChanges(current: object, patch: object, delta: object): object | undefined {
  const original = current as Record<string, unknown>;
  const values = patch as Record<string, unknown>;
  const changes = delta as Record<string, unknown>;
  const updated: Record<string, unknown> = { ...original };
  for (const field of new Set([...Object.keys(values), ...Object.keys(changes)])) {
    const value = values[field];
    const change = changes[field];
    if (isListDelta(change)) {
      const entries = original[field];
      if (!Array.isArray(entries) || value !== undefined) return undefined;
      const next = applyListDelta(entries as Array<Record<string, unknown>>, change);
      if (!next) return undefined;
      updated[field] = next;
    } else if (isRecord(value) || isRecord(change)) {
      const merged = mergeChanges(
        isRecord(original[field]) ? original[field] : {},
        isRecord(value) ? value : {},
        isRecord(change) ? change : {},
      );
      if (!merged) return undefined;
      updated[field] = merged;
    } else if (value !== undefined) {
      updated[field] = value;
    }
  }
  return updated;
}

function applyListDelta(
  entries: Array<Record<string, unknown>>,
  changes: ListDelta<Record<string, unknown>>,
): Array<Record<string, unknown>> | undefined {
  let next = changes.remove?.length
    ? entries.filter((entry) => !changes.remove!.some((match) => Object.entries(match).every(([key, expected]) => entry[key] === expected)))
    : entries;
  if (changes.update?.length) {
    if (changes.update.some((change) => !next.some((entry) => entry.id === change.id))) return undefined;
    next = next.map((entry) => {
      const change = changes.update!.find((item) => item.id === entry.id);
      return change ? { ...entry, ...change } : entry;
    });
  }
  for (const entry of changes.upsert ?? []) {
    const index = next.findIndex((item) => item.id === entry.id);
    next = index < 0 ? [...next, entry] : next.map((item, position) => (position === index ? entry : item));
  }
  if (changes.add?.length) {
    if (changes.add.some((entry) => next.some((item) => item.id === entry.id))) return undefined;
    next = [...next, ...changes.add];
  }
  return next;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isListDelta(value: unknown): value is ListDelta<Record<string, unknown>> {
  return isRecord(value) && LIST_OPS.some((op) => Array.isArray(value[op])) && Object.keys(value).every((key) => (LIST_OPS as readonly string[]).includes(key));
}

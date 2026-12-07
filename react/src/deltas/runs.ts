import type { RunSnapshot } from "@/server/protocol/schema";

/**
 * The one runs.list the console reads. The sidebar, the shell, the palette
 * and the welcome banner all take it, shorter lists as a prefix of it (it is
 * newest first), so a poll or a change touches one cache entry.
 */
export const RUN_LIST_INPUT = { limit: 500, fields: "summary" } as const;

const prefixes = new Map<number, (runs: readonly RunSnapshot[]) => RunSnapshot[]>();

/** A select for the newest `count` runs; one function per count, so the slice is memoised. */
export function newestRuns(count: number): (runs: readonly RunSnapshot[]) => RunSnapshot[] {
  let select = prefixes.get(count);
  if (!select) {
    select = (runs) => runs.slice(0, count);
    prefixes.set(count, select);
  }
  return select;
}

/** The raw fields a catalog row reads: its node count, version and base run. */
const SUMMARY_RAW = ["nodeCount", "version", "baseRunId", "owner"] as const;

/**
 * A run as a catalog row needs it: everything but its event log, and only
 * the raw fields a row reads. A row stands in for runs.get until that
 * answers, so it keeps the run's every top-level field.
 */
export function runSummary(run: RunSnapshot): RunSnapshot {
  const raw: Record<string, unknown> = {};
  for (const key of SUMMARY_RAW) {
    if (run.raw[key] !== undefined) {
      raw[key] = run.raw[key];
    }
  }
  return { ...run, events: [], raw };
}

/** A run's newest snapshot in the list: its row replaced, or a new run first. */
export function upsertRun(list: readonly RunSnapshot[], snapshot: RunSnapshot): RunSnapshot[] {
  const row = runSummary(snapshot);
  return list.some((run) => run.runId === snapshot.runId)
    ? list.map((run) => (run.runId === snapshot.runId ? row : run))
    : [row, ...list];
}

/** The catalog's row for a run, to show while runs.get reads the whole snapshot. */
export function runPlaceholder(list: readonly RunSnapshot[] | undefined, runId: string): RunSnapshot | undefined {
  return list?.find((run) => run.runId === runId);
}

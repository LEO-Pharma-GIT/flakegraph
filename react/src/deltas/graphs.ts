import type { RunSnapshot } from "@/server/protocol/schema";

// Graph-level changes as the run caches hold them: runs.list rows and each
// run's runs.get snapshot carry their graph's name and sharing.

/** A renamed graph: every run of it carries the new name. */
export function renameGraphRuns(list: readonly RunSnapshot[], graphId: string, graphName: string): RunSnapshot[] {
  return list.map((run) => (run.graphId === graphId ? { ...run, graphName } : run));
}

export function renameRun(run: RunSnapshot, graphId: string, graphName: string): RunSnapshot {
  return run.graphId === graphId ? { ...run, graphName } : run;
}

/** Deleted graphs, or one the viewer left, leave the list. */
export function dropGraphs(list: readonly RunSnapshot[], graphIds: readonly string[]): RunSnapshot[] {
  const gone = new Set(graphIds);
  return list.filter((run) => !gone.has(run.graphId));
}

/** How many people a graph is shared with now, on each of its runs. */
export function sharedGraphRuns(list: readonly RunSnapshot[], graphId: string, sharedWith: number): RunSnapshot[] {
  return list.map((run) => (run.graphId === graphId ? { ...run, sharedWith } : run));
}

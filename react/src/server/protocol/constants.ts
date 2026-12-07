/**
 * Protocol constants and helpers the browser needs, kept apart from the
 * Effect schemas in `./schema` so that importing one does not ship Effect to
 * the client. `./schema` re-exports everything here; client code imports
 * values from this module and only types from `./schema`.
 */
import type { GraphCounts, GraphDataset, RunSnapshot } from "./schema";

export const DEFAULT_PROVIDER_PARALLELISM = 12;

export const ARTIFACTS_UNAVAILABLE_STATUS = "unavailable";
export const SUCCESS_STATUSES = ["succeeded", "completed", "done", "success"] as const;
export const ACTIVE_STATUSES = [
  "pending",
  "planning",
  "queued",
  "running",
  "processing",
  "claimed",
  "submitted",
  "cancelling",
] as const;

/** The relation a folder entity links every entity of its documents with, unless named. */
export const DEFAULT_FOLDER_RELATION = "APPEARS_IN";

export function isActiveStatus(status: string): boolean {
  return (ACTIVE_STATUSES as readonly string[]).includes(status.toLowerCase());
}

export function isSuccessStatus(status: string): boolean {
  return (SUCCESS_STATUSES as readonly string[]).includes(status.toLowerCase());
}

export function displayName(snapshot: Pick<RunSnapshot, "graphName" | "graphId">): string {
  return snapshot.graphName || snapshot.graphId;
}

export function graphCounts(dataset: GraphDataset): GraphCounts {
  const full = dataset.runReport.app_full_counts;
  if (full && typeof full === "object") {
    const counts = full as Record<string, unknown>;
    return {
      documents: numberOr(counts.document, dataset.documents.length),
      nodes: numberOr(counts.node, dataset.nodes.length),
      edges: numberOr(counts.edge, dataset.edges.length),
      communities: numberOr(counts.community, dataset.communities.length),
      evidence: numberOr(counts.evidence, dataset.evidence.length),
    };
  }
  return {
    documents: dataset.documents.length,
    nodes: dataset.nodes.length,
    edges: dataset.edges.length,
    communities: dataset.communities.length,
    evidence: dataset.evidence.length,
  };
}

function numberOr(value: unknown, fallback: number): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

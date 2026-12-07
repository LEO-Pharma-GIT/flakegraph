import { mergeQueryChanges, type QueryDelta, type QueryPatch } from "@/lib/query-cache";
import type {
  ApiKey,
  HitlItem,
  IncrementalWatch,
  Perspective,
  PerspectiveLifecycle,
  Pin,
  ReviewDecision,
  WorkspaceState,
} from "@/server/workspace";

/**
 * What a workspace mutation changed, as the console's workspace.get cache
 * holds it. The router builds these from the state the write returned, so a
 * mutation answers with its change instead of the whole workspace and costs
 * no further reads; the client merges them with the same pure functions.
 * Every item named here is on a graph the caller was just allowed to write,
 * so the change never carries what workspace.get would hide from them.
 */
export type PublicApiKey = Omit<ApiKey, "secretHash">;
export type WorkspaceView = Omit<WorkspaceState, "lastConfigDigest" | "piiAcknowledged" | "apiKeys"> & {
  apiKeys: PublicApiKey[];
};
export type WorkspaceChanges = {
  workspacePatch?: QueryPatch<WorkspaceView>;
  workspaceDelta?: QueryDelta<WorkspaceView>;
};

/** The cached workspace with a mutation's change applied; undefined when it does not fit. */
export const applyWorkspaceChanges = (current: WorkspaceView, changes: WorkspaceChanges) =>
  mergeQueryChanges(current, changes.workspacePatch, changes.workspaceDelta);

export const suggestionModeChanges = (mode: WorkspaceState["suggestionMode"]): WorkspaceChanges => ({
  workspacePatch: { suggestionMode: mode },
});

export const identityChanges = (state: Pick<WorkspaceState, "identity" | "role">): WorkspaceChanges => ({
  workspacePatch: { identity: state.identity, role: state.role },
});

export const skippedFilesChanges = (runId: string, state: Pick<WorkspaceState, "skippedFiles">): WorkspaceChanges => ({
  workspacePatch: { skippedFiles: { [runId]: state.skippedFiles[runId] ?? [] } },
});

export const pinChanges = (pin: Pin): WorkspaceChanges => ({ workspaceDelta: { pins: { add: [pin] } } });

/** The sampled reviews the queue kept; a triple already queued is not queued twice. */
export const sampledReviewChanges = (sampled: readonly HitlItem[], state: Pick<WorkspaceState, "reviews">): WorkspaceChanges => {
  const ids = new Set(sampled.map((item) => item.id));
  return { workspaceDelta: { reviews: { add: state.reviews.filter((item) => ids.has(item.id)) } } };
};

export const reviewDecisionChanges = (id: string, decision: ReviewDecision): WorkspaceChanges => ({
  workspaceDelta: { reviews: { update: [{ id, decision }] } },
});

/** The new head version, and the graph's earlier versions as their lifecycles now stand. */
export const publishedVersionChanges = (graphId: string, state: Pick<WorkspaceState, "versions">): WorkspaceChanges => {
  const versions = state.versions.filter((item) => item.graphId === graphId);
  const head = versions.at(-1);
  return {
    workspaceDelta: {
      versions: {
        update: versions.slice(0, -1).map(({ id, lifecycle }) => ({ id, lifecycle })),
        add: head ? [head] : [],
      },
    },
  };
};

export const watchChanges = (watch: IncrementalWatch | undefined): WorkspaceChanges =>
  watch ? { workspaceDelta: { watches: { upsert: [watch] } } } : {};

/** An ingest moves the watch's window and records a draft version, unless the watch was paused. */
export const incrementalChanges = (id: string, state: Pick<WorkspaceState, "watches" | "versions">): WorkspaceChanges => {
  const watch = state.watches.find((item) => item.id === id);
  if (!watch || watch.paused) {
    return {};
  }
  const version = state.versions.findLast((item) => item.graphId === watch.graphId);
  return {
    workspaceDelta: { watches: { upsert: [watch] }, versions: { add: version ? [version] : [] } },
  };
};

/** A saved perspective moves to the end of the list, as the workspace keeps it. */
export const perspectiveChanges = (perspective: Perspective): WorkspaceChanges => ({
  workspaceDelta: { perspectives: { remove: [{ id: perspective.id }], add: [perspective] } },
});

export const promotedPerspectiveChanges = (id: string, lifecycle: PerspectiveLifecycle): WorkspaceChanges => ({
  workspaceDelta: { perspectives: { update: [{ id, lifecycle }] } },
});

/** A minted key as everyone may see it: never its secret or the secret's hash. */
export const apiKeyAddedChanges = ({
  secretHash: _secretHash,
  ...key
}: ApiKey): WorkspaceChanges & { workspaceDelta: { apiKeys: { add: PublicApiKey[] } } } => ({
  workspaceDelta: { apiKeys: { add: [key] } },
});

export const apiKeyRevokedChanges = (id: string): WorkspaceChanges => ({
  workspaceDelta: { apiKeys: { remove: [{ id }] } },
});

export const identityIncidentChanges = (state: Pick<WorkspaceState, "identityIncident">): WorkspaceChanges => ({
  workspacePatch: { identityIncident: state.identityIncident },
});

export const grantChanges = (state: Pick<WorkspaceState, "grants">): WorkspaceChanges => ({
  workspacePatch: { grants: state.grants },
});

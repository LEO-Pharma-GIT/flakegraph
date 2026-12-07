import "server-only";

import { TRPCError } from "@trpc/server";
import { ControlPlaneError } from "../protocol/errors";
import { isSuccessStatus, type GraphDataset, type RunSnapshot } from "../protocol/schema";
import { createContext, runEffect } from "../trpc/init";
import { loadWorkspace } from "../workspace";
import { AskHttpError } from "./errors";
import type { AskScope } from "./types";

export { AskHttpError } from "./errors";

/** What a console with no question pipeline answers: its models are for building graphs. */
export const NO_ASK_MODEL = "This console has no model to answer questions with. Explore the graph, or ask it from a console that has one.";

export async function resolveAskContext(headers: Headers) {
  try {
    return await createContext({ headers });
  } catch (error) {
    if (error instanceof TRPCError && error.code === "UNAUTHORIZED") {
      throw new AskHttpError(401, error.message, "unauthorized");
    }
    throw error;
  }
}

/** A finished run a question may be asked of, by a viewer allowed to ask. */
export interface AskRun {
  ctx: Awaited<ReturnType<typeof resolveAskContext>>;
  snapshot: RunSnapshot;
}

/**
 * Who asks, and of which run: refused with 401, 404 or 409 before anything is
 * answered. The graph itself is read by loadAskDataset, which an answer can
 * wait for while it starts.
 */
export async function resolveAskRun(args: { headers: Headers; runId: string }): Promise<AskRun> {
  const ctx = await resolveAskContext(args.headers);
  if (!ctx.controlPlane.capabilities.has("ask")) {
    throw new AskHttpError(409, NO_ASK_MODEL, "no_model");
  }
  let snapshot: RunSnapshot;
  try {
    snapshot = await runEffect(ctx.controlPlane.getRun(args.runId));
  } catch (error) {
    if (error instanceof ControlPlaneError && error.code === "not_found") {
      throw new AskHttpError(404, `Run ${args.runId} was not found.`, "not_found");
    }
    throw new AskHttpError(404, `Run ${args.runId} was not found.`, "not_found");
  }
  if (!isSuccessStatus(snapshot.status)) {
    throw new AskHttpError(
      409,
      `Graph ${args.runId} is ${snapshot.status}. Ask requires a finished graph.`,
      "not_ready",
    );
  }
  return { ctx, snapshot };
}

/** The run's graph as questions read it; an AskHttpError (409) when its artifacts cannot be read. */
export async function loadAskDataset({ ctx, snapshot }: AskRun): Promise<GraphDataset> {
  try {
    return await runEffect(ctx.controlPlane.loadRunGraph(snapshot, { purpose: "retrieval" }));
  } catch (error) {
    throw new AskHttpError(
      409,
      error instanceof Error ? error.message : "Graph artifacts are not available.",
      "artifacts_unavailable",
    );
  }
}

export async function perspectiveScope(
  perspectiveId: string | undefined,
  graphId: string,
): Promise<AskScope | undefined> {
  const id = perspectiveId?.trim();
  if (!id) {
    return undefined;
  }
  const workspace = await loadWorkspace();
  const perspective = workspace.perspectives.find((item) => item.id === id && item.graphId === graphId);
  if (!perspective) {
    throw new AskHttpError(400, `Perspective ${id} was not found on this graph.`, "unknown_perspective");
  }
  return { search: perspective.search, communityIds: perspective.communityIds };
}

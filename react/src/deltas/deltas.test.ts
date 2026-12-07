import { describe, expect, it } from "vitest";
import type { RunSnapshot } from "@/server/protocol/schema";
import { dropGraphs, renameGraphRuns, sharedGraphRuns } from "./graphs";
import { newestRuns, runPlaceholder, runSummary, upsertRun } from "./runs";
import {
  apiKeyAddedChanges,
  apiKeyRevokedChanges,
  applyWorkspaceChanges,
  pinChanges,
  suggestionModeChanges,
  type WorkspaceView,
} from "./workspace";

const run = (runId: string, graphId: string, extra: Partial<RunSnapshot> = {}) =>
  ({ runId, graphId, status: "succeeded", graphName: graphId, events: [], raw: {}, ...extra }) as RunSnapshot;

describe("run deltas", () => {
  it("keeps what a catalog row reads and drops the event log and the rest of raw", () => {
    const full = run("r1", "g1", {
      events: [{ message: "started" }] as unknown as RunSnapshot["events"],
      raw: { nodeCount: 12, version: 2, baseRunId: "r0", owner: "ALICE", config: { huge: true } },
    });
    const summary = runSummary(full);
    expect(summary.events).toEqual([]);
    expect(summary.raw).toEqual({ nodeCount: 12, version: 2, baseRunId: "r0", owner: "ALICE" });
    expect(summary.status).toBe(full.status);
  });

  it("replaces a run's row in place, or puts a new run first", () => {
    const list = [run("r2", "g2"), run("r1", "g1")];
    expect(upsertRun(list, run("r1", "g1", { status: "running" })).map((item) => [item.runId, item.status])).toEqual([
      ["r2", "succeeded"],
      ["r1", "running"],
    ]);
    expect(upsertRun(list, run("r3", "g1")).map((item) => item.runId)).toEqual(["r3", "r2", "r1"]);
  });

  it("serves shorter lists as one memoised prefix of the canonical list", () => {
    const list = [run("r3", "g3"), run("r2", "g2"), run("r1", "g1")];
    expect(newestRuns(2)).toBe(newestRuns(2));
    expect(newestRuns(2)(list).map((item) => item.runId)).toEqual(["r3", "r2"]);
    expect(runPlaceholder(list, "r2")?.graphId).toBe("g2");
    expect(runPlaceholder(undefined, "r2")).toBeUndefined();
  });
});

describe("graph deltas", () => {
  const list = [run("r1", "g1"), run("r2", "g2"), run("r3", "g1")];

  it("renames every run of a graph", () => {
    expect(renameGraphRuns(list, "g1", "New").map((item) => item.graphName)).toEqual(["New", "g2", "New"]);
  });

  it("drops deleted or left graphs and counts shares on each run", () => {
    expect(dropGraphs(list, ["g1"]).map((item) => item.runId)).toEqual(["r2"]);
    expect(sharedGraphRuns(list, "g2", 3).map((item) => item.sharedWith)).toEqual([undefined, 3, undefined]);
  });
});

describe("workspace deltas", () => {
  const workspace = {
    suggestionMode: "off",
    pins: [],
    apiKeys: [{ id: "k1", name: "first", owner: "ALICE", createdAt: "2026-01-01T00:00:00Z" }],
  } as unknown as WorkspaceView;

  it("patches settings and adds items without the rest of the workspace", () => {
    expect(applyWorkspaceChanges(workspace, suggestionModeChanges("auto-fill"))?.suggestionMode).toBe("auto-fill");
    const pin = { id: "p1", graphId: "g1", targetId: "n1", kind: "node", note: "", createdAt: "" } as never;
    expect(applyWorkspaceChanges(workspace, pinChanges(pin))?.pins).toEqual([pin]);
  });

  it("never carries a key's secret hash, and revokes by id", () => {
    const changes = apiKeyAddedChanges({
      id: "k2",
      name: "second",
      owner: "ALICE",
      createdAt: "2026-01-02T00:00:00Z",
      secretHash: "hash-that-must-not-leave",
    } as never);
    expect(JSON.stringify(changes)).not.toContain("hash-that-must-not-leave");
    const added = applyWorkspaceChanges(workspace, changes);
    expect(added?.apiKeys.map((key) => key.id)).toEqual(["k1", "k2"]);
    expect(applyWorkspaceChanges(added!, apiKeyRevokedChanges("k1"))?.apiKeys.map((key) => key.id)).toEqual(["k2"]);
  });
});

import { mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { Effect } from "effect";
import { describe, expect, it, vi } from "vitest";
import { catalogChanged, listRunRecords, runDirectory, snapshotFromRecord, writeRunRecord } from "../catalog";
import { fromCause } from "../protocol/errors";
import type { ControlPlane } from "../protocol/runtime";
import type { IngestionRequest } from "../protocol/schema";
import { controlledPlane, NO_ACCESS } from "./controlled-plane";
import { loadAccess } from "./store";

vi.mock("../db/client", () => ({ postgresGraphExists: async () => null, postgresRunExists: async () => null }));

const alice = "ALICE@EXAMPLE.COM";
const bob = "BOB@EXAMPLE.COM";
const run$ = <A, E>(effect: Effect.Effect<A, E>) => Effect.runPromise(effect);
const effect = <A>(action: () => Promise<A>) => Effect.tryPromise({ try: action, catch: (cause) => fromCause(cause, "synthetic failure") });

/** A runtime over the catalog that counts how often its runs are listed. */
function catalogRuntime(root: string, duringScan: (count: number) => void = () => undefined) {
  const scans = { count: 0 };
  const inner = {
    runtime: "local", capabilities: new Set(),
    listRuns: () => effect(async () => {
      scans.count += 1;
      const records = await listRunRecords(root, Number.MAX_SAFE_INTEGER);
      duringScan(scans.count);
      return records.map(({ record }) => snapshotFromRecord(record));
    }),
    getRun: (runId: string) => effect(async () => {
      const found = (await listRunRecords(root)).find(({ record }) => record.runId === runId);
      if (!found) throw new Error("unknown run");
      return snapshotFromRecord(found.record);
    }),
    submit: (input: IngestionRequest) => effect(async () => snapshotFromRecord(await writeRunRecord(runDirectory(root, input.jobId), {
      runId: input.jobId, graphId: input.graphId, runtime: "local", owner: alice, status: "queued",
    }))),
  } as unknown as ControlPlane;
  return { inner, scans };
}

const as = (inner: ControlPlane, root: string, userName = alice) =>
  controlledPlane(inner, { userName, email: "", roles: [] }, root, { strict: true });

async function catalog(...runs: Array<[runId: string, graphId: string, owner: string | null]>) {
  const root = await mkdtemp(path.join(tmpdir(), "fg-access-scan-"));
  for (const [runId, graphId, owner] of runs) {
    await writeRunRecord(runDirectory(root, runId), { runId, graphId, runtime: "local", owner, status: "succeeded" });
  }
  return root;
}

const provider = { provider: "fake", model: null, endpoint: null, apiKeyEnvironmentVariable: null, dimension: null, options: {} };
const request = (jobId: string, graphId: string): IngestionRequest => ({
  runtime: "local", jobId, graphId, graphName: null, sourceKind: "s3", source: { bucket: "synthetic" },
  ocr: provider, llm: provider, embedding: provider,
  output: { kind: "local_files", workspacePath: "/synthetic/output", snowflake: null },
  baseConfigPath: null, includeGlobs: ["**/*"], cacheProvider: "none",
  providerParallelism: 1, runtimeOptions: {}, ontology: null, revision: null, priority: "bulk",
});

describe("one run scan shared across requests", () => {
  it("scans once for concurrent and back-to-back requests, and filters per viewer", async () => {
    const root = await catalog(["run_a", "graph_a", alice], ["run_b", "graph_b", bob]);
    const { inner, scans } = catalogRuntime(root);
    const [mine, theirs] = await Promise.all([run$(as(inner, root).listRuns()), run$(as(inner, root, bob).listRuns())]);
    await run$(as(inner, root).visibleGraphs());
    expect(scans.count).toBe(1);
    expect(mine.map((run) => run.runId)).toEqual(["run_a"]);
    expect(theirs.map((run) => run.runId)).toEqual(["run_b"]);
  });

  it("lists a run just submitted on the next request", async () => {
    const root = await catalog(["run_a", "graph_a", alice]);
    const { inner } = catalogRuntime(root);
    expect(await run$(as(inner, root).listRuns())).toHaveLength(1);
    await run$(as(inner, root).submit(request("run_new", "graph_new")));
    expect((await run$(as(inner, root).listRuns())).map((run) => run.runId).sort()).toEqual(["run_a", "run_new"]);
  });

  it("scans again once a run record changes", async () => {
    const root = await catalog(["run_a", "graph_a", alice]);
    const { inner, scans } = catalogRuntime(root);
    await run$(as(inner, root).listRuns());
    await writeRunRecord(runDirectory(root, "run_a"), { status: "failed" });
    expect((await run$(as(inner, root).listRuns()))[0]?.status).toBe("failed");
    expect(scans.count).toBe(2);
  });
});

describe("owners found from the runs", () => {
  it("are written down once, so later checks read them from the store", async () => {
    const root = await catalog(["run_old", "graph_a", alice], ["run_b", "graph_b", bob], ["run_none", "graph_c", null]);
    const { inner, scans } = catalogRuntime(root);
    expect((await run$(as(inner, root).getRun("run_old"))).owner).toBe(alice);
    expect((await loadAccess(root)).graphs.graph_a?.owner).toBe(alice);
    await run$(as(inner, root).listRuns());
    const graphs = (await loadAccess(root)).graphs;
    expect([graphs.graph_b?.owner, graphs.graph_c]).toEqual([bob, undefined]);
    // Who may see what is what it was: the runs' submitter owns the graph, nobody owns the ownerless one.
    await expect(run$(as(inner, root, bob).getRun("run_old"))).rejects.toThrow(NO_ACCESS);
    await expect(run$(as(inner, root).getRun("run_none"))).rejects.toThrow(NO_ACCESS);
    const before = scans.count;
    await writeRunRecord(runDirectory(root, "run_new"), { runId: "run_new", graphId: "graph_d", runtime: "local", owner: null, status: "failed" });
    expect((await run$(as(inner, root).getRun("run_old"))).access).toBe("owner");
    expect(scans.count).toBe(before);
  });

  it("wait for the next scan when the catalog changed since theirs", async () => {
    const root = await catalog(["run_a", "graph_a", alice]);
    // The catalog changes - as a deletion would - while the first scan is under way.
    const { inner } = catalogRuntime(root, (count) => { if (count === 1) catalogChanged(); });
    await run$(as(inner, root).listRuns());
    expect((await loadAccess(root)).graphs.graph_a).toBeUndefined();
    await run$(as(inner, root).listRuns());
    expect((await loadAccess(root)).graphs.graph_a?.owner).toBe(alice);
  });
});

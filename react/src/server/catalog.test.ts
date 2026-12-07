import * as fs from "node:fs/promises";
import { mkdtemp, stat, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { Effect } from "effect";
import { describe, expect, it, vi } from "vitest";
import { catalogGeneration, listRunRecords, readRunRecord, runDirectory, writeRunRecord } from "./catalog";
import { LocalRuntime } from "./runtime/local";

vi.mock("node:fs/promises", async (original) => {
  const actual = await original<typeof import("node:fs/promises")>();
  return { ...actual, readFile: vi.fn(actual.readFile) };
});

/** Files read since the last call, by name. */
function readsOf(name: string): number {
  return vi.mocked(fs.readFile).mock.calls.filter(([file]) => path.basename(String(file)) === name).length;
}

describe("run records", () => {
  it("keeps a cancel that lands while a status poll is writing", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "fg-catalog-"));
    const directory = runDirectory(root, "run_a");
    await writeRunRecord(directory, { runId: "run_a", graphId: "graph_a", runtime: "local", status: "running" });
    // A poll that read the record as running writes its refresh after the cancel was issued.
    await Promise.all([
      writeRunRecord(directory, { status: "cancelled", cancellationRequestedAt: "2026-01-01T00:00:00.000Z" }),
      writeRunRecord(directory, { status: "running", documentsCompleted: 3 }),
    ]);
    const record = await readRunRecord(directory);
    expect(record).toMatchObject({ status: "cancelled", cancellationRequestedAt: "2026-01-01T00:00:00.000Z", documentsCompleted: 3 });
  });

  it("leaves an unchanged record alone, and only a change beyond progress moves the catalog", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "fg-catalog-"));
    const directory = runDirectory(root, "run_a");
    await writeRunRecord(directory, { runId: "run_a", graphId: "graph_a", runtime: "local", status: "running" });
    const file = path.join(directory, "run.json");
    const before = await stat(file);
    const generation = catalogGeneration();
    await writeRunRecord(directory, { status: "running" });
    expect((await stat(file)).ino).toBe(before.ino);
    await writeRunRecord(directory, { documentsCompleted: 2, updatedAt: "2026-01-01T00:00:00.000Z" });
    expect(catalogGeneration()).toBe(generation);
    await writeRunRecord(directory, { status: "succeeded" });
    expect(catalogGeneration()).toBeGreaterThan(generation);
  });

  it("parses each run record once per version", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "fg-catalog-"));
    for (const id of ["run_a", "run_b"]) {
      await writeRunRecord(runDirectory(root, id), { runId: id, graphId: `graph_${id}`, runtime: "local", status: "failed" });
    }
    vi.mocked(fs.readFile).mockClear();
    await listRunRecords(root);
    expect(readsOf("run.json")).toBe(2);
    const listed = await listRunRecords(root);
    expect(readsOf("run.json")).toBe(2);
    listed[0]!.record.status = "changed by a caller";
    await writeRunRecord(runDirectory(root, "run_a"), { status: "succeeded" });
    const again = new Map((await listRunRecords(root)).map(({ record }) => [record.runId, record.status]));
    expect(again).toEqual(new Map([["run_a", "succeeded"], ["run_b", "failed"]]));
  });

  it("reads graph names once for a whole local run list", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "fg-catalog-"));
    for (const id of ["run_a", "run_b", "run_c"]) {
      await writeRunRecord(runDirectory(root, id), { runId: id, graphId: `graph_${id}`, runtime: "local", status: "failed" });
    }
    await writeFile(path.join(root, "graph-names.json"), JSON.stringify({ graph_run_b: "Named graph" }));
    vi.mocked(fs.readFile).mockClear();
    const runs = await Effect.runPromise(new LocalRuntime(root, root).listRuns());
    expect(readsOf("graph-names.json")).toBe(1);
    expect(new Map(runs.map((run) => [run.runId, run.graphName]))).toEqual(
      new Map([["run_a", null], ["run_b", "Named graph"], ["run_c", null]]),
    );
    // Runs are checked at once but listed in the catalog's order, newest first.
    expect(runs.map((run) => run.runId)).toEqual((await listRunRecords(root)).map(({ record }) => record.runId));
  });

  it("checks each listed run's graph files as before", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "fg-catalog-"));
    const output = (name: string) => path.join(root, "graphs", name);
    const write = async (name: string, files: Record<string, string>) => {
      await fs.mkdir(output(name), { recursive: true });
      for (const [file, text] of Object.entries(files)) await writeFile(path.join(output(name), file), text);
    };
    const report = (runId: string) => JSON.stringify({ job_id: runId, graph_id: "graph_a" });
    await write("complete", { "nodes.json": "[]", "edges.json": "[]", "run_report.json": report("run_done") });
    await write("superseded", { "nodes.json": "[]", "edges.json": "[]", "run_report.json": report("run_other") });
    await write("report_only", { "run_report.json": report("run_partial") });
    await write("recovered", { "nodes.json": "[]", "edges.json": "[]", "run_report.json": report("run_lost") });
    const runs: Array<[string, string, string]> = [
      ["run_done", "succeeded", "complete"], ["run_old", "succeeded", "superseded"],
      ["run_partial", "succeeded", "report_only"], ["run_lost", "running", "recovered"], ["run_gone", "running", "missing"],
    ];
    for (const [runId, status, name] of runs) {
      await writeRunRecord(runDirectory(root, runId), { runId, graphId: "graph_a", runtime: "local", status, outputPath: output(name) });
    }
    const listed = await Effect.runPromise(new LocalRuntime(root, root).listRuns());
    expect(Object.fromEntries(listed.map((run) => [run.runId, run.status]))).toEqual({
      run_done: "succeeded", run_old: "unavailable", run_partial: "unavailable",
      run_lost: "succeeded", run_gone: "interrupted",
    });
  });
});

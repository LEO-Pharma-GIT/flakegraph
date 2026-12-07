import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import status from "./__fixtures__/fleet-status/distributed-status.json";
import type { RunSummaryRows } from "./db/client";

const store = vi.hoisted(() => ({ present: true, reads: 0, rows: null as unknown }));
const cli = vi.hoisted(() => ({ calls: [] as string[][] }));

vi.mock("./db/client", () => ({
  createDrizzle: () => (store.present ? {} : null),
  runSummaryRows: async (runId: string) => {
    store.reads += 1;
    return runId === "run-processing" ? store.rows : null;
  },
}));
vi.mock("./cli", async (original) => ({
  ...(await original<typeof import("./cli")>()),
  runFlakegraph: async (args: string[]) => {
    cli.calls.push(args);
    const stdout = args[1] === "digest" ? JSON.stringify(status.settings) : JSON.stringify({ run: { id: args[3] } });
    return { exitCode: 0, stdout, stderr: "" };
  },
}));

const { fleetRunStatus } = await import("./fleet-run-status");
const runs = status.runs as unknown as Record<string, { rows: RunSummaryRows; now: string }>;

describe("fleet run status", () => {
  beforeEach(() => {
    // The moment the recorded run was read, so its verdict is the recorded one.
    vi.useFakeTimers({ toFake: ["Date"], now: new Date(runs["run-processing"]!.now) });
    store.present = true;
    store.reads = 0;
    store.rows = runs["run-processing"]!.rows;
    cli.calls = [];
  });
  afterEach(() => {
    vi.useRealTimers();
  });

  it("reads the store, not a CLI per poll, and shares one reading among viewers", async () => {
    const payloads = await Promise.all([1, 2, 3].map(() => fleetRunStatus("run-processing", null, "/repo")));
    expect(store.reads).toBe(1);
    expect(payloads[0]).toBe(payloads[2]);
    expect(payloads[0]).toMatchObject({ run: { id: "run-processing" }, diagnostics: { state: "processing" } });
    expect(cli.calls).toEqual([["distributed", "digest"]]);

    vi.setSystemTime(Date.now() + 2_500);
    await fleetRunStatus("run-processing", null, "/repo");
    expect(store.reads).toBe(2);
    // The configuration's digest is asked once, not per poll.
    expect(cli.calls).toHaveLength(1);
  });

  it("answers nothing for a run the store does not hold, as the CLI's failure did", async () => {
    expect(await fleetRunStatus("unknown-run", null, "/repo")).toBeNull();
  });

  it("answers nothing when the run's configuration is gone, as the CLI could not load it", async () => {
    expect(await fleetRunStatus("run-processing", "/no/such/config.yaml", "/repo")).toBeNull();
    expect(cli.calls).toEqual([]);
  });

  it("still asks the CLI when the console has no store of its own", async () => {
    store.present = false;
    expect(await fleetRunStatus("cli-run", "/configs/run.yaml", "/repo")).toEqual({ run: { id: "cli-run" } });
    expect(cli.calls).toEqual([["distributed", "status", "--run-id", "cli-run", "--config", "/configs/run.yaml"]]);
  });
});

import { describe, expect, it, vi } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import type { QueryRetrievalPlan } from "./types";

const planned: Array<{ query: string; signal?: AbortSignal }> = [];
vi.mock("./planner", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./planner")>()),
  planQueryRetrieval: async (query: string, signal?: AbortSignal) => {
    planned.push({ query, signal });
    return { mode: "local", highLevelKeywords: [], lowLevelKeywords: ["kelp"] };
  },
}));

const { graphSearch } = await import("./graph-search");

const dataset = {
  graphId: "g",
  nodes: [{ id: "n1", name: "Kelp", description: "A seaweed" }],
  edges: [],
  communities: [],
  evidence: [],
  documents: [],
  chunks: [],
  discardedWindows: [],
  rejectedRecords: [],
  failedDocuments: [],
  runReport: {},
  graphMetrics: {},
} as GraphDataset;

describe("graphSearch", () => {
  it("plans a query once per question, with the question's signal", async () => {
    const plans = new Map<string, Promise<QueryRetrievalPlan>>();
    const stop = new AbortController();
    const first = await graphSearch(dataset, { query: "kelp forests", plans, abortSignal: stop.signal });
    const again = await graphSearch(dataset, { query: "kelp forests", plans, abortSignal: stop.signal });
    await graphSearch(dataset, { query: "otters", plans, abortSignal: stop.signal });
    expect(planned.map((call) => call.query)).toEqual(["kelp forests", "otters"]);
    expect(planned[0]?.signal).toBe(stop.signal);
    expect(again.entities).toEqual(first.entities);
    expect(first.entities.map((entity) => entity.id)).toEqual(["n1"]);
  });
});

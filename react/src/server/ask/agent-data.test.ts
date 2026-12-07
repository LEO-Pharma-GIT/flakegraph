import { MockLanguageModelV4 } from "ai/test";
import type { LanguageModelV4, LanguageModelV4CallOptions } from "@ai-sdk/provider";
import { describe, expect, it, vi } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import { attachDataTableRows } from "../graph-retrieval";

const calls: LanguageModelV4CallOptions[] = [];
// The data call the model makes on its first step with tools.
let dataCall: object = {};
const usage = {
  inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined },
  outputTokens: { total: 1, text: 1, reasoning: undefined },
};
const model = new MockLanguageModelV4({
  doGenerate: async (options): Promise<Awaited<ReturnType<LanguageModelV4["doGenerate"]>>> => {
    calls.push(options);
    const finish = (unified: "stop" | "tool-calls") => ({ finishReason: { unified, raw: undefined }, usage, warnings: [] });
    // The classification is the one call made without tools.
    if (!options.tools?.length) {
      return { content: [{ type: "text", text: JSON.stringify({ scope: "other", assumptions: [], counts: false }) }], ...finish("stop") };
    }
    if (calls.filter((call) => call.tools?.length).length === 1) {
      return { content: [{ type: "tool-call", toolCallId: "d1", toolName: "queryDataTable", input: JSON.stringify(dataCall) }], ...finish("tool-calls") };
    }
    return { content: [{ type: "text", text: "The answer." }], ...finish("stop") };
  },
});

const resolved = () => ({ languageModel: model, provider: "openai", modelId: "test", billed: false, structuredOptions: {} });
vi.mock("./model", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./model")>()),
  resolveAskModel: resolved,
  resolveReaderModel: resolved,
}));

const { createAskAgent } = await import("./agent");

/** A graph of one invented survey file whose table has a coded region column. */
function surveyGraph(): GraphDataset {
  const dataset = {
    graphId: "g",
    nodes: [],
    edges: [],
    communities: [],
    documents: [{ id: "file_1", file_id: "file_1", source_uri: "s3://b/survey.csv", summary: "Title: Survey" }],
    chunks: [],
    evidence: [],
    runReport: {},
    graphMetrics: {},
    discardedWindows: [],
    rejectedRecords: [],
    failedDocuments: [],
  } as unknown as GraphDataset;
  const region = [1, 2, 2, 1];
  attachDataTableRows(dataset, {
    tables: [{ id: "t1", file_id: "file_1", document_id: "file_1", name: "Answers", row_count: region.length, codebook: "Codes" }],
    columns: [
      {
        id: "c",
        table_id: "t1",
        position: 0,
        name: "region",
        type: "number",
        role: "dimension",
        value_labels_json: JSON.stringify({ "1": "Region North", "2": "Region South" }),
        profile_json: JSON.stringify({ answered: 4, numbers: 4, distinct: 2, zeros: false, min: 1, max: 2, mean: 1.5, top: [["1", 2], ["2", 2]] }),
      },
    ],
    values: { segments: async () => [{ columnId: "c", rowStart: 0, valuesJson: JSON.stringify(region) }] },
  });
  return dataset;
}

/** The prompt of the agent's step after its data call. */
async function afterDataCall(call: object): Promise<string> {
  calls.length = 0;
  dataCall = call;
  await createAskAgent({ dataset: surveyGraph() }).generate({ prompt: "What share of respondents are in Region North?" });
  return JSON.stringify(calls.filter((options) => options.tools?.length)[1]?.prompt);
}

describe("a data call refused for its form", () => {
  it("is followed by a reminder to correct it and run it again", async () => {
    const prompt = await afterDataCall({ table: "Share of respondents in Region North", measure: "share" });

    expect(prompt).toContain("No data table");
    expect(prompt).toContain("A data tool refused your call");
  });

  it("leaves a call that computed a number without the reminder", async () => {
    const prompt = await afterDataCall({ table: "t1", measure: "share", columns: ["region"], values: ["Region North"] });

    expect(prompt).toContain("50% (2 of n = 4)");
    expect(prompt).not.toContain("A data tool refused your call");
  });
});

describe("the instructions for a graph with data tables", () => {
  it("keep the population a question names, each table's own labels, and a report's own definitions", async () => {
    const prompt = await afterDataCall({ table: "t1" });

    expect(prompt).toContain("Add no filter it does not ask for");
    expect(prompt).toContain("A code's label holds only in its own table");
    expect(prompt).toContain("first find how the report defines it");
    expect(prompt).toContain("report both bases");
  });
});

import { simulateReadableStream } from "ai";
import { MockLanguageModelV4 } from "ai/test";
import type { LanguageModelV4, LanguageModelV4CallOptions, LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { describe, expect, it, vi } from "vitest";
import type { GraphDataset } from "../protocol/schema";

const calls: LanguageModelV4CallOptions[] = [];
let classification = "";
// Forced calls the engine answers with another tool, as one that ignores a forced choice does.
let strays = 0;
const usage = {
  inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined },
  outputTokens: { total: 1, text: 1, reasoning: undefined },
};
async function respond(options: LanguageModelV4CallOptions): Promise<Awaited<ReturnType<LanguageModelV4["doGenerate"]>>> {
    calls.push(options);
    // The classification is the one call made without tools.
    if (!options.tools?.length) {
      return { content: [{ type: "text", text: classification }], finishReason: { unified: "stop", raw: undefined }, usage, warnings: [] };
    }
    if (options.toolChoice?.type === "required") {
      if (strays > 0) {
        strays -= 1;
        return {
          content: [{ type: "tool-call", toolCallId: `s${strays}`, toolName: "listDocuments", input: "{}" }],
          finishReason: { unified: "tool-calls", raw: undefined },
          usage,
          warnings: [],
        };
      }
      return {
        content: [{ type: "tool-call", toolCallId: "t1", toolName: options.tools?.[0]?.name ?? "", input: JSON.stringify({ question: "q" }) }],
        finishReason: { unified: "tool-calls", raw: undefined },
        usage,
        warnings: [],
      };
    }
    return { content: [{ type: "text", text: "The answer." }], finishReason: { unified: "stop", raw: undefined }, usage, warnings: [] };
}
const model = new MockLanguageModelV4({
  doGenerate: respond,
  // The console streams its answers, and a stream goes on past a step that broke its forced choice.
  doStream: async (options) => {
    const { content, finishReason } = await respond(options);
    const parts = content.flatMap((part): LanguageModelV4StreamPart[] =>
      part.type === "text"
        ? [{ type: "text-start", id: "t" }, { type: "text-delta", id: "t", delta: part.text }, { type: "text-end", id: "t" }]
        : [part as LanguageModelV4StreamPart],
    );
    return {
      stream: simulateReadableStream<LanguageModelV4StreamPart>({
        chunks: [{ type: "stream-start", warnings: [] }, ...parts, { type: "finish", finishReason, usage }],
      }),
    };
  },
});

vi.mock("./model", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./model")>()),
  resolveAskModel: () => ({ languageModel: model, provider: "openai", modelId: "test", billed: false, structuredOptions: {} }),
}));

const { createAskAgent } = await import("./agent");

const dataset = {
  graphId: "g",
  nodes: [{ id: "n", name: "Node" }],
  edges: [],
  communities: [],
  documents: [{ id: "doc_a", source_uri: "s3://b/a.pdf", folder: "study-1", summary: "Title: A" }],
  chunks: [],
  evidence: [],
  runReport: {},
  graphMetrics: {},
  discardedWindows: [],
  rejectedRecords: [],
  failedDocuments: [],
} as unknown as GraphDataset;

describe("a question that spans documents", () => {
  it("starts by reading the documents one by one, told what it takes for granted", async () => {
    calls.length = 0;
    classification = JSON.stringify({ scope: "collection", assumptions: ["Every study surveyed growers"], counts: true });
    const result = await createAskAgent({ dataset }).generate({ prompt: "How many studies surveyed growers?" });

    expect(result.text).toBe("The answer.");
    const first = calls[1];
    expect(first?.toolChoice).toEqual({ type: "required" });
    // Offered alone, as an engine may stream past the forced choice.
    expect(first?.tools?.map((tool) => tool.name)).toEqual(["readEachDocument"]);
    expect(JSON.stringify(first?.prompt)).toContain("Every study surveyed growers");
  });

  it("asks again for the reading when the engine calls another tool instead", async () => {
    calls.length = 0;
    classification = JSON.stringify({ scope: "collection", assumptions: [], counts: false });
    strays = 2;
    const result = await createAskAgent({ dataset }).stream({ prompt: "Which studies surveyed growers?" });
    const errors = [];
    for await (const part of result.fullStream) if (part.type === "error") errors.push(part);
    const [steps, text] = [await result.steps, await result.text];

    // Nothing failed: the answer the stray calls lead to keeps what each document says.
    expect(errors).toEqual([]);
    const forced = calls.filter((call) => call.toolChoice?.type === "required").map((call) => call.tools?.map((tool) => tool.name));
    expect(forced).toEqual([["readEachDocument"], ["readEachDocument"], ["readEachDocument"]]);
    expect(steps.flatMap((step) => step.toolCalls.map((call) => call.toolName))).toEqual(["listDocuments", "listDocuments", "readEachDocument"]);
    expect(text).toBe("The answer.");
  });

  it("leaves a question about one document to the model's own choice of tools", async () => {
    calls.length = 0;
    classification = JSON.stringify({ scope: "one_document", assumptions: [], counts: false });
    await createAskAgent({ dataset }).generate({ prompt: "What did study A find?" });

    expect(calls[1]?.toolChoice).toEqual({ type: "auto" });
  });
});

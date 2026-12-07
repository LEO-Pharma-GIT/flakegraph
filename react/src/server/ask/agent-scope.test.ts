import { simulateReadableStream } from "ai";
import { MockLanguageModelV4 } from "ai/test";
import type { LanguageModelV4, LanguageModelV4CallOptions, LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { describe, expect, it, vi } from "vitest";
import type { GraphDataset } from "../protocol/schema";

const calls: LanguageModelV4CallOptions[] = [];
let classification = "";
let forcedInput: object = { question: "q" };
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
        content: [{ type: "tool-call", toolCallId: "t1", toolName: options.tools?.[0]?.name ?? "", input: JSON.stringify(forcedInput) }],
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

const resolved = () => ({ languageModel: model, provider: "openai", modelId: "test", billed: false, structuredOptions: {} });
vi.mock("./model", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./model")>()),
  resolveAskModel: resolved,
  resolveReaderModel: resolved,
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

// A question asked after an earlier answer in the same conversation.
const later = (question: string) => [
  { role: "user" as const, content: "Which studies are there?" },
  { role: "assistant" as const, content: "Study A." },
  { role: "user" as const, content: question },
];

describe("a question that spans documents", () => {
  it("starts by reading the documents one by one for the question as asked, without a model call, told what it takes for granted", async () => {
    calls.length = 0;
    classification = JSON.stringify({ scope: "collection", assumptions: ["Every study surveyed growers"], counts: true });
    const result = await createAskAgent({ dataset }).stream({ prompt: "How many studies surveyed growers?" });
    const chunks = [];
    for await (const part of result.fullStream) chunks.push(part.type);
    const steps = await result.steps;

    expect(await result.text).toBe("The answer.");
    // The reading ran, and streamed, as the model's own call would have.
    expect(steps[0]?.toolCalls.map((call) => [call.toolName, call.input])).toEqual([["readEachDocument", { question: "How many studies surveyed growers?" }]]);
    expect(JSON.stringify(steps[0]?.toolResults)).toContain("Read 1 document");
    expect(chunks).toContain("tool-result");
    // No model was asked for it: the first call offered tools is the agent's next step, free to choose among them all.
    const first = calls.find((call) => call.tools?.length);
    expect(first?.toolChoice).toEqual({ type: "auto" });
    expect(first?.tools?.length).toBeGreaterThan(1);
    expect(calls.filter((call) => call.toolChoice?.type === "required")).toEqual([]);
    // The reading comes after the question and what it takes for granted, as the model's call did.
    const prompt = JSON.stringify(first?.prompt);
    expect(prompt).toContain("Every study surveyed growers");
    expect(prompt.indexOf("Every study surveyed growers")).toBeLessThan(prompt.indexOf(`"toolName":"readEachDocument"`));
  });

  it("asks the model for the reading of a later question in a conversation, which may name earlier documents", async () => {
    calls.length = 0;
    classification = JSON.stringify({ scope: "collection", assumptions: ["Every study surveyed growers"], counts: true });
    await createAskAgent({ dataset }).generate({ messages: later("How many studies surveyed growers?") });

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
    const result = await createAskAgent({ dataset }).stream({ messages: later("Which studies surveyed growers?") });
    const errors = [];
    for await (const part of result.fullStream) if (part.type === "error" || part.type === "tool-error") errors.push(part);
    const [steps, text] = [await result.steps, await result.text];

    // Nothing failed: the stray calls ran, and the answer they lead to is still checked.
    expect(errors).toEqual([]);
    const ran = steps.flatMap((step) => step.toolResults.map((result) => result.toolName));
    expect(ran.filter((name) => name === "listDocuments")).toHaveLength(2);

    const forced = calls.filter((call) => call.toolChoice?.type === "required").map((call) => call.tools?.map((tool) => tool.name));
    expect(forced).toEqual([["readEachDocument"], ["readEachDocument"], ["readEachDocument"]]);
    expect(JSON.stringify(steps.map((step) => step.toolResults))).toContain("Read 1 document");
    expect(text).toBe("The answer.");
  });

  it("reads its own selection when every id the model names is made up", async () => {
    calls.length = 0;
    classification = JSON.stringify({ scope: "collection", assumptions: [], counts: false });
    forcedInput = { question: "What did study A find?", documentIds: ["doc_made_up"] };
    const result = await createAskAgent({ dataset }).generate({ messages: later("Which studies surveyed growers?") });
    forcedInput = { question: "q" };

    const read = JSON.stringify(result.steps[0]?.toolResults);
    expect(read).not.toContain("GRAPH_DOCUMENT_SCOPE_MISMATCH");
    expect(read).toContain("Read 1 document");
  });

  it("reads the documents a model names in a list it sent as JSON text", async () => {
    calls.length = 0;
    classification = JSON.stringify({ scope: "collection", assumptions: [], counts: false });
    forcedInput = { question: "What did study A find?", documentIds: '["doc_a"]' };
    const result = await createAskAgent({ dataset }).stream({ messages: later("Which studies surveyed growers?") });
    const errors = [];
    for await (const part of result.fullStream) if (part.type === "error" || part.type === "tool-error") errors.push(part);
    const steps = await result.steps;
    forcedInput = { question: "q" };

    expect(errors).toEqual([]);
    expect(JSON.stringify(steps[0]?.toolResults)).toContain("Read 1 document");
  });

  it("starts a question about one document from its passages, not its card", async () => {
    calls.length = 0;
    classification = JSON.stringify({ scope: "one_document", assumptions: [], counts: false });
    await createAskAgent({ dataset }).generate({ prompt: "What did study A find?" });

    expect(calls[1]?.toolChoice).toEqual({ type: "required" });
    expect(calls[1]?.tools?.map((tool) => tool.name)).toEqual(["searchPassages"]);
    // Then the document its passages point to is read for the whole question.
    expect(calls[2]?.toolChoice).toEqual({ type: "required" });
    expect(calls[2]?.tools?.map((tool) => tool.name)).toEqual(["readEachDocument"]);
    // The agent's next step, after any screening the reading makes.
    const next = calls.slice(3).find((call) => call.tools?.length);
    expect(next?.toolChoice).toEqual({ type: "auto" });
    expect(next?.tools?.length).toBeGreaterThan(1);
  });

  it("adds its own selection when the model names several documents for a question taken to be about one", async () => {
    calls.length = 0;
    classification = JSON.stringify({ scope: "one_document", assumptions: [], counts: false });
    forcedInput = { question: "How did growers differ between the north and the south?", query: "growers", documentIds: ["doc_a", "doc_b"] };
    const document = (id: string) => ({ id, source_uri: `s3://b/${id}.pdf`, folder: id, summary: `Title: Growers ${id}` });
    const several = { ...dataset, documents: ["doc_a", "doc_b", "doc_c"].map(document) } as unknown as GraphDataset;
    const result = await createAskAgent({ dataset: several }).generate({ prompt: "How did growers differ between the north and the south?" });
    forcedInput = { question: "q" };

    expect(JSON.stringify(result.steps.map((step) => step.toolResults))).toContain("Read 3 documents");
  });

  it("leaves any other question to the model's own choice of tools", async () => {
    calls.length = 0;
    classification = JSON.stringify({ scope: "other", assumptions: [], counts: false });
    await createAskAgent({ dataset }).generate({ prompt: "What is a lantern?" });

    expect(calls[1]?.toolChoice).toEqual({ type: "auto" });
  });
});

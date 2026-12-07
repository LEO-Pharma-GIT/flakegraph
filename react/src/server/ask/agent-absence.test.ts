import { simulateReadableStream } from "ai";
import { MockLanguageModelV4 } from "ai/test";
import type { LanguageModelV4, LanguageModelV4CallOptions, LanguageModelV4Content, LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { describe, expect, it, vi } from "vitest";
import type { GraphDataset } from "../protocol/schema";

/**
 * An agent whose answer gives up while a document that would show it went
 * unread: the answer is held back, the document read, and the answer written
 * again - on an invented study of two waves in one region.
 */

const usage = {
  inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined },
  outputTokens: { total: 1, text: 1, reasoning: undefined },
};
// What the agent's steps answer, in turn: a tool to call, or text.
let script: ({ tool: string; input: object } | { text: string })[] = [];
let classification = "";
const stepCalls: LanguageModelV4CallOptions[] = [];
const readerPrompts: string[] = [];

async function respond(options: LanguageModelV4CallOptions): Promise<Awaited<ReturnType<LanguageModelV4["doGenerate"]>>> {
  const system = JSON.stringify(options.prompt[0]);
  let content: LanguageModelV4Content[];
  if (options.tools?.length) {
    stepCalls.push(options);
    const next = script.shift() ?? { text: "Done." };
    content = "tool" in next ? [{ type: "tool-call", toolCallId: `t${stepCalls.length}`, toolName: next.tool, input: JSON.stringify(next.input) }] : [{ type: "text", text: next.text }];
  } else if (system.includes("You classify one question")) {
    content = [{ type: "text", text: classification }];
  } else {
    readerPrompts.push(JSON.stringify(options.prompt));
    content = [{ type: "text", text: JSON.stringify({ facts: [], answer: "", premise_issues: [], relevant: false }) }];
  }
  const calling = content.some((part) => part.type === "tool-call");
  return { content, finishReason: { unified: calling ? "tool-calls" : "stop", raw: undefined }, usage, warnings: [] };
}

const model = new MockLanguageModelV4({
  doGenerate: respond,
  doStream: async (options) => {
    const { content, finishReason } = await respond(options);
    const parts = content.flatMap((part): LanguageModelV4StreamPart[] =>
      part.type === "text"
        ? [{ type: "text-start", id: "t" }, { type: "text-delta", id: "t", delta: part.text }, { type: "text-end", id: "t" }]
        : [part as LanguageModelV4StreamPart],
    );
    return { stream: simulateReadableStream<LanguageModelV4StreamPart>({ chunks: [{ type: "stream-start", warnings: [] }, ...parts, { type: "finish", finishReason, usage }] }) };
  },
});

const resolved = () => ({ languageModel: model, provider: "openai", modelId: "test", billed: false, structuredOptions: {} });
vi.mock("./model", async (importOriginal) => ({
  ...(await importOriginal<typeof import("./model")>()),
  resolveAskModel: resolved,
  resolveReaderModel: resolved,
}));

const { createAskAgent } = await import("./agent");
const { createAskTools } = await import("./tools");

const summary = (title: string, date: string) => `Title: ${title}\nDate: ${date}\nPlaces: Region North`;
const dataset = {
  graphId: "g",
  nodes: [],
  edges: [],
  communities: [],
  documents: [
    { id: "doc_post", filename: "Product Alpha survey_Region North_post-launch W1.pptx", folder: "Study 7 post-launch", summary: summary("Product Alpha 1st post-launch wave - Region North", "2031-03") },
    { id: "doc_pre", filename: "Product Alpha survey_Region North_pre-launch.pptx", folder: "Study 7 pre-launch", summary: summary("Product Alpha country report - Region North", "2030-08") },
    { id: "doc_other", filename: "Product Gamma tracker.pptx", folder: "Study 9", summary: "Title: Product Gamma tracker\nDate: 2029-01\nPlaces: Region South" },
  ],
  chunks: [
    { id: "c_post", file_id: "doc_post", page_number: 4, content: "Spontaneous awareness of Product Alpha after launch: 73% of Region North buyers." },
    { id: "c_pre", file_id: "doc_pre", page_number: 12, content: "Before launch, 37% of Region North buyers named Product Alpha unaided." },
    { id: "c_other", file_id: "doc_other", page_number: 1, content: "Product Gamma tracking in Region South." },
  ],
  evidence: [],
  runReport: {},
  graphMetrics: {},
  discardedWindows: [],
  rejectedRecords: [],
  failedDocuments: [],
} as unknown as GraphDataset;

const QUESTION = "For Product Alpha in Region North, what changed in spontaneous awareness from its pre-launch survey to its post-launch wave 1?";
const classify = (places: string[]) =>
  JSON.stringify({ scope: "other", assumptions: [], counts: false, entities: [], aspects: [], phrasings: [], filter: { organizations: [], role: "any", places, from_year: null, to_year: null, samples: [] } });

describe("an answer that gives up while a matching document is unread", () => {
  it("is held back, the document read, and the answer written again with the reason", async () => {
    stepCalls.length = 0;
    readerPrompts.length = 0;
    classification = classify(["Region North"]);
    script = [
      { tool: "findDocuments", input: { query: "Product Alpha Region North" } },
      { tool: "readEachDocument", input: { question: "What was awareness after launch?", documentIds: ["doc_post"] } },
      { text: "Post-launch awareness was 73%. The deck gives no pre-launch figure, so the change cannot be calculated." },
      { text: "Awareness went from 37% before launch to 73% in post-launch wave 1." },
    ];
    const result = await createAskAgent({ dataset }).stream({ prompt: QUESTION });
    const written: string[] = [];
    for await (const part of result.fullStream) if (part.type === "text-delta") written.push(part.text);
    const steps = await result.steps;

    // The reworded reading still read for the question as asked, with the agent's wording only as its focus.
    expect(readerPrompts[0]).toContain(QUESTION);
    expect(readerPrompts[0]).toContain("The agent's focus for each document: What was awareness after launch?");
    // The answer that gave up was never sent; a reading of the unread wave took its place.
    expect(written.join("")).toBe("Awareness went from 37% before launch to 73% in post-launch wave 1.");
    const followUp = steps[2]?.toolCalls[0];
    expect(followUp?.toolName).toBe("readEachDocument");
    expect(followUp?.input).toEqual({ question: QUESTION, documentIds: ["doc_pre"] });
    expect(JSON.stringify(steps[2]?.toolResults)).toContain('"readDocumentIds":["doc_pre"]');
    // The step that wrote it again was told why.
    expect(JSON.stringify(stepCalls[3]?.prompt)).toContain("The deck gives no pre-launch figure");
    expect(JSON.stringify(stepCalls[3]?.prompt)).toContain("It was held back");
    expect(await result.text).toBe("Awareness went from 37% before launch to 73% in post-launch wave 1.");
  });

  it("is given as written when it does not give up", async () => {
    stepCalls.length = 0;
    classification = classify(["Region North"]);
    script = [
      { tool: "findDocuments", input: { query: "Product Alpha Region North" } },
      { tool: "readEachDocument", input: { question: QUESTION, documentIds: ["doc_post"] } },
      { text: "Post-launch awareness was 73%." },
    ];
    const result = await createAskAgent({ dataset }).generate({ prompt: QUESTION });
    expect(result.text).toBe("Post-launch awareness was 73%.");
    expect(result.steps).toHaveLength(3);
  });

  it("that rejects the premise from a document searched by name is sent to search the collection first", async () => {
    stepCalls.length = 0;
    classification = classify(["Region North"]);
    const question = "How far had Product Alpha been adopted in Region North?";
    script = [
      { tool: "searchPassages", input: { query: "adoption", documentIds: ["doc_other"] } },
      { text: "The premise does not hold: the survey has no Region North respondents." },
      { text: "37% before launch, per the pre-launch survey." },
    ];
    const result = await createAskAgent({ dataset }).generate({ prompt: question });
    expect(result.steps[1]?.toolCalls[0]?.toolName).toBe("searchPassages");
    expect(result.steps[1]?.toolCalls[0]?.input).toEqual({ query: question });
    expect(JSON.stringify(stepCalls[2]?.prompt)).toContain("the collection itself had not been searched");
    expect(result.text).toBe("37% before launch, per the pre-launch survey.");
  });
});

describe("a reading the agent makes for an answer it held back", () => {
  it("reads the documents it names and no selection of its own, for a question across documents", async () => {
    const scope = JSON.parse(classify([])) as { filter: object };
    const tools = createAskTools({
      dataset,
      question: { asked: QUESTION, scope: { scope: "several_documents", assumptions: [], counts: false, entities: [], aspects: [], phrasings: [], filter: { ...scope.filter, organizations: [], role: null, places: [], fromYear: null, toYear: null, samples: [] } } },
    });
    const options = { messages: [], context: {} };
    const followUp = (await tools.readEachDocument.execute!({ question: QUESTION, documentIds: ["doc_pre"] }, { ...options, toolCallId: "follow-up-1" })) as Record<string, unknown>;
    expect(followUp.selection).toBeUndefined();
    expect(followUp.readDocumentIds).toEqual(["doc_pre"]);
    const own = (await tools.readEachDocument.execute!({ question: QUESTION, documentIds: ["doc_pre"] }, { ...options, toolCallId: "t1" })) as Record<string, unknown>;
    expect(own.selection).toBeDefined();
  });
});

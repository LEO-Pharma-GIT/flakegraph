import { MockLanguageModelV4 } from "ai/test";
import { describe, expect, it, vi } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import type { AskModel } from "./model";
import { EMPTY_FILTER, type QuestionScope } from "./question-scope";

let screenReply: (prompt: string) => string = () => JSON.stringify({ drop: [] });
const screenPrompts: string[] = [];
const screenOptions: unknown[] = [];

function scriptedModel(): AskModel {
  const languageModel = new MockLanguageModelV4({
    doGenerate: async ({ prompt, providerOptions }) => {
      const text = JSON.stringify(prompt);
      screenPrompts.push(text);
      screenOptions.push(providerOptions);
      return {
        content: [{ type: "text", text: screenReply(text) }],
        finishReason: { unified: "stop", raw: undefined },
        usage: {
          inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined },
          outputTokens: { total: 1, text: 1, reasoning: undefined },
        },
        warnings: [],
      };
    },
  });
  // A reader set to think for its readings.
  return { languageModel, provider: "openai", modelId: "reader", billed: false, structuredOptions: { providerOptions: { openai: { reasoningEffort: "high" } } } };
}

vi.mock("./model", async (importOriginal) => {
  const original = await importOriginal<typeof import("./model")>();
  return { ...original, resolveAskModel: () => scriptedModel(), resolveReaderModel: () => scriptedModel() };
});

const { documentsNaming, selectDocuments } = await import("./select-documents");

const card = (fields: Record<string, unknown>) => JSON.stringify({ document_type: "report", ...fields });
const documents = [
  { id: "doc_orchard", source_uri: "s3://b/orchard.pdf", folder: "trial", summary: "Title: Orchard trial\nTopics: irrigation; apples", card: card({ organizations: [{ name: "Field Lab", role: "author" }] }) },
  { id: "doc_soil", source_uri: "s3://b/soil.pdf", folder: "soil", summary: "Title: Soil survey\nTopics: soil pH", card: card({ organizations: [{ name: "Seed Bank", role: "author" }] }) },
  { id: "doc_vines", source_uri: "s3://b/vines.pdf", folder: "vines", summary: "Title: Vineyard notes\nTopics: drip irrigation of vines", card: card({}) },
  { id: "doc_cattle", source_uri: "s3://b/cattle.pdf", folder: "cattle", summary: "Title: Cattle feed\nTopics: feed costs", card: card({}) },
];
const chunks = documents.map((document, index) => ({ id: `chunk_${index}`, document_id: document.id, content: document.summary, chunk_index: 0, page_number: 1 }));
const graph = {
  graphId: "graph",
  nodes: [
    { id: "node_drip", name: "Drip irrigation", aliases: ["trickle irrigation"], source_chunk_ids: ["chunk_2"] },
    { id: "node_lab", name: "Field Lab", aliases: [], source_chunk_ids: ["chunk_0"] },
  ],
  edges: [],
  communities: [],
  evidence: [],
  documents,
  chunks,
  discardedWindows: [],
  rejectedRecords: [],
  failedDocuments: [],
  runReport: {},
  graphMetrics: {},
} as unknown as GraphDataset;

const scope = (fields: Partial<QuestionScope>): QuestionScope => ({
  scope: "several_documents",
  assumptions: [],
  counts: false,
  entities: [],
  aspects: [],
  phrasings: [],
  filter: EMPTY_FILTER,
  ...fields,
});

describe("documentsNaming", () => {
  it("finds an entity's documents under its name or an alias, and a longer name holding the term", () => {
    expect([...documentsNaming(graph, "Trickle irrigation")]).toEqual(["doc_vines"]);
    expect([...documentsNaming(graph, "drip")]).toEqual(["doc_vines"]);
    expect([...documentsNaming(graph, "dr")]).toEqual([]);
    expect([...documentsNaming(graph, "irrigation")]).toEqual(["doc_vines"]);
  });
});

describe("selectDocuments", () => {
  it("takes record and entity matches as they are and screens only the search candidates", async () => {
    screenPrompts.length = 0;
    // The screen leaves out nothing it is shown.
    screenReply = () => JSON.stringify({ drop: [] });
    const selection = await selectDocuments({
      dataset: graph,
      question: "What did trickle irrigation change in Field Lab's reports?",
      words: "trickle irrigation soil pH",
      scope: scope({ entities: ["trickle irrigation"], filter: { ...EMPTY_FILTER, organizations: ["Field Lab"], role: "author" } }),
      embedding: null,
    });

    const ids = selection.cards.map((item) => item.documentId);
    expect(ids.slice(0, 2).sort()).toEqual(["doc_orchard", "doc_vines"]);
    // Only the soil survey matches the search besides them; the cattle report matches nothing and is no candidate.
    expect(selection.trace).toMatchObject({ total: 4, records: 1, entities: 1, searched: 1, screened: 1, chosen: 3 });
    expect(ids[2]).toBe("doc_soil");
    // The screen does not think, whatever the reader's readings do.
    expect(screenOptions.at(-1)).toEqual({ openai: { reasoningEffort: "none" } });
    // Exact matches are never shown to the screen.
    expect(screenPrompts.join("")).not.toContain("Orchard trial");
    expect(screenPrompts.join("")).not.toContain("Vineyard notes");

    // A card the screen leaves out is not read; the exact matches still are.
    screenReply = () => JSON.stringify({ drop: [1] });
    const screened = await selectDocuments({
      dataset: graph,
      question: "What did trickle irrigation change in Field Lab's reports?",
      words: "trickle irrigation soil pH",
      scope: scope({ entities: ["trickle irrigation"], filter: { ...EMPTY_FILTER, organizations: ["Field Lab"], role: "author" } }),
      embedding: null,
    });
    expect(screened.trace).toMatchObject({ searched: 1, screened: 0, chosen: 2 });
    expect(screened.cards.map((item) => item.documentId).sort()).toEqual(["doc_orchard", "doc_vines"]);
  });

  it("keeps a whole batch the screen cannot judge", async () => {
    screenReply = () => "not json";
    const kept = await selectDocuments({ dataset: graph, question: "Anything on feed?", words: "feed", scope: scope({}), embedding: null });
    expect(kept.trace.screened).toBe(kept.trace.searched);
  });
});

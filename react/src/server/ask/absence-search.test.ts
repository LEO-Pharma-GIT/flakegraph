import { describe, expect, it, vi } from "vitest";
import type { GraphDataset } from "../protocol/schema";

const searches: Array<{ query: string; documentIds?: readonly string[] }> = [];
let failing = false;
vi.mock("./passages", async (importOriginal) => {
  const original = await importOriginal<typeof import("./passages")>();
  return {
    ...original,
    searchPassages: async (dataset: GraphDataset, options: Parameters<typeof original.searchPassages>[1]) => {
      searches.push(options);
      if (failing) throw new Error("engine unavailable");
      return original.searchPassages(dataset, { ...options, embedding: null, reranker: null });
    },
  };
});
const { searchForAbsences } = await import("./absence-search");

const dataset = {
  graphId: "g",
  nodes: [],
  edges: [],
  communities: [],
  evidence: [],
  documents: [
    { id: "doc_panel", filename: "Expert panel.pptx" },
    { id: "doc_plan", filename: "Plan.pptx" },
  ],
  chunks: [
    { id: "c1", document_id: "doc_panel", page_number: 7, text: "After the panel met, the approval date for Product Alpha in Region North was set: 4 May 2031." },
    { id: "c2", document_id: "doc_plan", page_number: 2, text: "Orchard budget and staffing for the coming season." },
  ],
} as unknown as GraphDataset;
const answer = "No document states an approval date for Product Alpha in Region North.";

describe("searchForAbsences", () => {
  it("brings back the passage that states what the answer says is missing, under its sentence", async () => {
    const found = await searchForAbsences({ dataset, question: "When was Product Alpha approved?", answer });
    expect(found).toContain(`The answer says: "${answer}"`);
    expect(found).toContain("Expert panel.pptx p7: After the panel met");
  });

  it("stays within the documents the asker chose", async () => {
    const found = await searchForAbsences({ dataset, question: "When was Product Alpha approved?", answer, scope: { documentIds: ["doc_plan"] } });
    expect(searches.at(-1)?.documentIds).toEqual(["doc_plan"]);
    expect(found ?? "").not.toContain("4 May 2031");
  });

  it("searches nothing for an answer that misses nothing, and never fails an answer", async () => {
    searches.length = 0;
    expect(await searchForAbsences({ dataset, question: "Q?", answer: "It was approved on 4 May 2031." })).toBeNull();
    expect(searches).toEqual([]);
    failing = true;
    expect(await searchForAbsences({ dataset, question: "Q?", answer })).toBeNull();
    failing = false;
  });
});

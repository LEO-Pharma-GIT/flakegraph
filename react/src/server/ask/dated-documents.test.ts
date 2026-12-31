import { describe, expect, it } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import { DATED_DOCUMENTS, datedDocuments, monthsNamed } from "./dated-documents";

const doc = (id: string, date: string) => ({
  id,
  source_uri: `s3://bucket/farms/${id}.pdf`,
  folder: "farms",
  summary: `Title: ${id}`,
  card: JSON.stringify({ title: id, document_type: "report", date, date_source: "document" }),
});

function graph(documents: ReturnType<typeof doc>[]): GraphDataset {
  return {
    graphId: "graph",
    nodes: [],
    edges: [],
    communities: [],
    evidence: [],
    documents,
    chunks: documents.map((document, at) => ({ id: `chunk_${at}`, document_id: document.id, text: `Frost damaged the orchard in block ${at}.`, page_number: 1 })),
    discardedWindows: [],
    rejectedRecords: [],
    failedDocuments: [],
    runReport: {},
    graphMetrics: {},
  } as unknown as GraphDataset;
}

const ASKED = "What damaged the orchard, according to the site visits of early May 2031?";
const search = (documents: ReturnType<typeof doc>[]) => ({ query: "orchard frost damage", available: new Set(documents.map((document) => document.id)) });

describe("monthsNamed", () => {
  it("reads months however they are written, and no lone year or month", () => {
    expect(monthsNamed("From May 2031 to Sept. 2031, and on 3 December 2030 or Jan 14, 2032")).toEqual(new Set(["2031-05", "2031-09", "2030-12", "2032-01"]));
    expect(monthsNamed("What may 12 growers do in 2031, or in March?")).toEqual(new Set());
  });
});

describe("datedDocuments", () => {
  const documents = [doc("doc_visit", "2031-05-04"), doc("doc_trial", "2031-06"), doc("doc_undated", "")];

  it("adds the documents of the month named when none of those chosen is of it", async () => {
    expect(await datedDocuments(graph(documents), ASKED, ["doc_trial"], search(documents))).toEqual(["doc_visit"]);
  });

  it("adds none when one chosen is of that month, the question names no month, or it is out of scope", async () => {
    expect(await datedDocuments(graph(documents), ASKED, ["doc_visit"], search(documents))).toEqual([]);
    expect(await datedDocuments(graph(documents), "What damaged the orchard?", ["doc_trial"], search(documents))).toEqual([]);
    expect(await datedDocuments(graph(documents), ASKED, ["doc_trial"], { ...search(documents), available: new Set(["doc_trial"]) })).toEqual([]);
  });

  it("takes only the best matching ones of a month with many", async () => {
    const many = Array.from({ length: DATED_DOCUMENTS + 4 }, (_, at) => doc(`doc_${at}`, "2031-05"));
    const found = await datedDocuments(graph(many), ASKED, [], search(many));
    expect(found.length).toBeGreaterThan(0);
    expect(found.length).toBeLessThanOrEqual(DATED_DOCUMENTS);
  });
});

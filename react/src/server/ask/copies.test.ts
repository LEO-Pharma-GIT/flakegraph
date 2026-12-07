import { describe, expect, it } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import { findDocuments, queryCatalogue, recordedRole, renderCards, renderCatalogueQuery } from "./catalogue";
import { documentCopies, renderCopies } from "./copies";
import { renderFindings, renderStudies, studyFindings, type DocumentFinding } from "./per-document";
import { loadedDataset, scopeDataset } from "./scope";
import { selectDocuments } from "./select-documents";
import { createAskTools } from "./tools";

// A regional report of an invented study: enough distinct lines that one in a hundred is a line.
const reportLines = (region: string, from = 0) =>
  Array.from({ length: 120 }, (_, line) => `Region ${region}: Product Alpha preference ${line + from}% among wave ${line + 1} respondents`);

/**
 * A document's chunks as the pipeline writes them: its location page, then
 * each page cut into two chunks that overlap, the first ending inside a line.
 */
function chunked(documentId: string, location: string, pages: string[], cut: number): Record<string, unknown>[] {
  const chunks: Record<string, unknown>[] = [
    { id: `${documentId}-0`, document_id: documentId, page_number: 0, chunk_index: 0, content: location, start_offset: 0, end_offset: location.length },
  ];
  pages.forEach((text, index) => {
    const page = index + 1;
    const split = Math.floor(text.length * cut);
    const first = text.slice(0, split + 40);
    const second = text.slice(split);
    chunks.push(
      { id: `${documentId}-${page}a`, document_id: documentId, page_number: page, chunk_index: chunks.length, content: first, start_offset: 0, end_offset: first.length },
      { id: `${documentId}-${page}b`, document_id: documentId, page_number: page, chunk_index: chunks.length + 1, content: second, start_offset: split, end_offset: text.length },
    );
  });
  return chunks;
}

const location = (folder: string, file: string) => `Location: ${folder}/${file}\nFolder: ${folder}\nFile: ${file}`;
const north = reportLines("North");
const pagesOf = (lines: string[], picture: string) => [
  [...lines.slice(0, 60), `Figure (photo): ${picture}`].join("\n"),
  lines.slice(60).join("\n"),
];
const edition = [...north.slice(0, 115), ...reportLines("North", 500).slice(115)];

const card = (fields: Record<string, unknown>) => JSON.stringify({ title: "", document_type: "report", ...fields });
const preparedBy = (name: string) => card({ date: "2021", organizations: [{ name, role: "author" }] });

function graph(): GraphDataset {
  return {
    graphId: "graph",
    nodes: [],
    edges: [],
    communities: [],
    evidence: [],
    documents: [
      { id: "doc_north", source_uri: "s3://bucket/Study 7/north.pptx", folder: "Study 7", summary: "Title: Study 7 North report", card: preparedBy("Agency One") },
      { id: "doc_south", source_uri: "s3://bucket/Study 7/south.pptx", folder: "Study 7", summary: "Title: Study 7 South report", card: preparedBy("Agency One") },
      {
        id: "doc_north_copy",
        source_uri: "s3://bucket/Archive/Study 7 again/north-final.pptx",
        folder: "Archive/Study 7 again",
        summary: "Title: Study 7 North report (final)",
        card: preparedBy("Agency One"),
      },
      { id: "doc_north_next", source_uri: "s3://bucket/Study 8/north.pptx", folder: "Study 8", summary: "Title: Study 8 North report", card: preparedBy("Agency Two") },
      { id: "doc_logo_a", source_uri: "s3://bucket/Logos/a.pptx", folder: "Logos", summary: "Title: Logo" },
      { id: "doc_logo_b", source_uri: "s3://bucket/Logos/b.pptx", folder: "Logos", summary: "Title: Logo" },
    ],
    chunks: [
      ...chunked("doc_north", location("Study 7", "north.pptx"), pagesOf(north, "a person reading a report at a desk"), 0.3),
      ...chunked("doc_south", location("Study 7", "south.pptx"), pagesOf(reportLines("South"), "a map of the south"), 0.3),
      // The same file filed again: its location, the reading of its picture and where its chunks are cut all differ.
      ...chunked(
        "doc_north_copy",
        location("Archive/Study 7 again", "north-final.pptx"),
        pagesOf(north, "someone at a desk with an open report"),
        0.55,
      ),
      // The next edition: five of its lines are new.
      ...chunked("doc_north_next", location("Study 8", "north.pptx"), pagesOf(edition, "a person reading a report at a desk"), 0.3),
      ...chunked("doc_logo_a", location("Logos", "a.pptx"), ["Agency One"], 0.5),
      ...chunked("doc_logo_b", location("Logos", "b.pptx"), ["Agency One"], 0.5),
    ],
    discardedWindows: [],
    rejectedRecords: [],
    failedDocuments: [],
    runReport: {},
    graphMetrics: {},
  } as unknown as GraphDataset;
}

describe("documentCopies", () => {
  it("finds a file filed again, whatever its location, picture readings and chunk cuts", () => {
    const copies = documentCopies(graph());

    expect(copies.groups).toEqual([{ documentIds: ["doc_north", "doc_north_copy"], differingLines: 0 }]);
  });

  it("keeps the next edition, and documents with too little text to tell apart, as documents of their own", () => {
    const { groupOf } = documentCopies(graph());

    expect(groupOf.has("doc_north_next")).toBe(false);
    expect(groupOf.has("doc_logo_a")).toBe(false);
    expect(groupOf.has("doc_south")).toBe(false);
  });

  it("says in how many lines a copy saved again with an edit differs", () => {
    const base = graph();
    const edited = [...north.slice(0, 119), "Region North: fieldwork closed early"];
    const dataset = {
      ...base,
      documents: [...base.documents, { id: "doc_north_edited", source_uri: "s3://bucket/Study 7/north-v2.pptx", folder: "Study 7" }],
      chunks: [...base.chunks, ...chunked("doc_north_edited", location("Study 7", "north-v2.pptx"), pagesOf(edited, "a desk"), 0.3)],
    };

    const group = documentCopies(dataset).groupOf.get("doc_north_edited");

    expect(group).toEqual({ documentIds: ["doc_north", "doc_north_copy", "doc_north_edited"], differingLines: 1 });
    expect(renderCopies([{ documentId: "doc_north_edited", name: "north-v2.pptx", folder: "Study 7" }], 1)).toBe(
      "Also filed as north-v2.pptx (doc_north_edited) [folder Study 7] - the same text but for 1 line: one document, to count once and cite from either file.",
    );
  });

  it("finds copies in the graph as loaded and narrows them to a scope's documents", () => {
    const dataset = graph();
    const both = scopeDataset(dataset, { documentIds: ["doc_north", "doc_north_copy", "doc_south"] });
    const one = scopeDataset(dataset, { documentIds: ["doc_north", "doc_south"] });

    expect(loadedDataset(both)).toBe(dataset);
    expect(documentCopies(both).groups.map((group) => group.documentIds)).toEqual([["doc_north", "doc_north_copy"]]);
    expect(documentCopies(one).groups).toEqual([]);
  });

  it("finds copies when a scope keeps only some of their chunks", () => {
    // A perspective on one entity keeps the chunks it was found in: a different page of each file.
    const dataset = { ...graph(), nodes: [{ id: "alpha", name: "Product Alpha", source_chunk_ids: ["doc_north-1a", "doc_north_copy-2b"] }] };
    const scoped = scopeDataset(dataset, { search: "Product Alpha" });

    expect(scoped.chunks.map((chunk) => chunk.id)).toEqual(["doc_north-1a", "doc_north_copy-2b"]);
    expect(documentCopies(scoped).groups.map((group) => group.documentIds)).toEqual([["doc_north", "doc_north_copy"]]);
  });
});

describe("copies in the catalogue", () => {
  it("lists a document filed twice once, naming its other file", () => {
    const text = renderCards(findDocuments(graph()));

    expect(text.split("\n")[0]).toBe("6 of 6 documents match, which are 5 distinct documents: 1 is a copy of another that matches; showing 5.");
    expect(text).toContain(
      "## north.pptx (doc_north)\nLocation: Study 7\n" +
        "Also filed as north-final.pptx (doc_north_copy) [folder Archive/Study 7 again] - the same text: one document, to count once and cite from either file.",
    );
    expect(text).not.toContain("## north-final.pptx");
  });

  it("counts distinct documents and their folders, and numbers each document once", () => {
    const result = queryCatalogue(graph(), { organizations: ["Agency One"], role: "author" }, "author");
    const text = renderCatalogueQuery(result, "author");

    expect(text.split("\n")[0]).toBe(
      "3 of 6 documents match, in 2 folders. Of them, 1 is a copy of another that matches - one document filed again, in another folder or under another name - " +
        "so they are 2 distinct documents, in 1 folder: count each once. 2 documents have no record and match only by text.",
    );
    expect(text).toContain("- Agency One: 2 documents in 3 files (north.pptx = north-final.pptx; south.pptx)");
    expect(text).toContain("1. north.pptx (doc_north) [folder Study 7]: ");
    expect(text).toContain("   Also filed as north-final.pptx (doc_north_copy) [folder Archive/Study 7 again]");
    expect(text).toContain("2. south.pptx (doc_south) [folder Study 7]: ");
    expect(text).not.toContain("3. ");
  });

  it("ranks groups by distinct documents", () => {
    const base = graph();
    // Two files of one document no longer outrank two documents.
    const dataset = {
      ...base,
      documents: [
        ...base.documents.map((document) => (document.id === "doc_south" ? { ...document, card: preparedBy("Agency Three") } : document)),
        { id: "doc_west", source_uri: "s3://bucket/Study 9/west.pptx", folder: "Study 9", card: preparedBy("Agency Two") },
      ],
    };

    const groups = queryCatalogue(dataset, {}, "author").groups!;

    expect(groups.map((group) => [group.value, group.distinct, group.documents.length])).toEqual([
      ["Agency Two", 2, 2],
      ["Agency One", 1, 2],
      ["Agency Three", 1, 1],
    ]);
  });

  it("counts each document once in the records a reading is given", () => {
    expect(recordedRole(graph(), { organizations: ["Agency One"], role: "author" })).toBe(
      [
        "By their records, 2 documents are prepared by Agency One, in 3 files:",
        "1. north.pptx [folder Study 7]",
        "   Also filed as north-final.pptx (doc_north_copy) [folder Archive/Study 7 again] - the same text: one document, to count once and cite from either file.",
        "2. south.pptx [folder Study 7]",
        "Count another document as prepared by Agency One only where a quote from it says so; a reading that says so without such a quote is not enough.",
      ].join("\n"),
    );
  });
});

describe("copies in document reading", () => {
  it("chooses each document once, whichever of its files it is filed as", async () => {
    const selection = await selectDocuments({
      dataset: graph(),
      question: "What preference for Product Alpha did the North region report?",
      words: "Region North Product Alpha preference",
      embedding: null,
    });
    const chosen = selection.cards.map((card) => card.documentId);

    expect(chosen).toContain("doc_north");
    expect(chosen).not.toContain("doc_north_copy");
  });

  it("names the other files of a document in its finding and counts it once", () => {
    const finding: DocumentFinding = {
      documentId: "doc_north",
      documentName: "north.pptx",
      group: "Study 7",
      relevant: true,
      answer: "Preference for Product Alpha rose.",
      facts: [{ statement: "Preference rose to 42%.", quote: "42%", page: 2, kind: "result" }] as DocumentFinding["facts"],
      copies: { files: [{ documentId: "doc_north_copy", name: "north-final.pptx", folder: "Archive/Study 7 again" }], differingLines: 0 },
    };
    const text = renderFindings([finding], undefined, { counts: true });

    expect(text).toContain("One of those that bear on it is filed more than once: each was read once, from one of its files, and is one document to count once");
    expect(text).toContain("1. north.pptx [folder Study 7]; also filed as north-final.pptx [folder Archive/Study 7 again]");
    expect(text).toContain(
      "## north.pptx (doc_north)\nAlso filed as north-final.pptx (doc_north_copy) [folder Archive/Study 7 again] - the same text",
    );
    const studies = studyFindings([finding]);
    expect(studies[0]?.alsoFiledAs).toEqual(["north-final.pptx [folder Archive/Study 7 again]"]);
    expect(renderStudies(studies)).toContain("- **north.pptx** (also filed as north-final.pptx [folder Archive/Study 7 again]) (p. 2): ");
  });

  it("lists every file and says which hold the same text", async () => {
    const tools = createAskTools({ dataset: graph() });
    const listed = (await tools.listDocuments.execute!({}, { toolCallId: "fixture", messages: [], context: {} })) as {
      documents: { id: string; sameTextAs?: string[] }[];
      distinctDocuments?: number;
    };

    expect(listed.documents).toHaveLength(6);
    expect(listed.distinctDocuments).toBe(5);
    expect(listed.documents.find((document) => document.id === "doc_north_copy")?.sameTextAs).toEqual(["doc_north"]);
  });
});

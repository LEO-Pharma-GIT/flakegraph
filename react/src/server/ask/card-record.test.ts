import { describe, expect, it } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import { parseRecord, renderRecord } from "./card-record";
import { queryCatalogue, recordedRole, renderCatalogueQuery } from "./catalogue";
import { renderFindings } from "./per-document";

function dataset(documents: Record<string, unknown>[]): GraphDataset {
  return {
    graphId: "graph",
    nodes: [],
    edges: [],
    communities: [],
    evidence: [],
    documents,
    chunks: [],
    discardedWindows: [],
    rejectedRecords: [],
    failedDocuments: [],
    runReport: {},
    graphMetrics: {},
  } as unknown as GraphDataset;
}

const card = (fields: Record<string, unknown>) => JSON.stringify({ title: "", document_type: "report", ...fields });

const graph = dataset([
  {
    id: "doc_orchard",
    source_uri: "s3://bucket/farms/orchard-trial.pdf",
    folder: "farms/trial",
    summary: "Title: Orchard trial",
    card: card({
      date: "2020-09",
      date_source: "document",
      places: ["North valley"],
      organizations: [
        { name: "Field Lab Ltd", role: "author" },
        { name: "Valley Growers", role: "commissioner" },
      ],
      samples: [{ group: "orchard owners", count: 12 }],
    }),
  },
  {
    id: "doc_soil",
    source_uri: "s3://bucket/farms/soil-survey.pdf",
    folder: "farms/soil",
    summary: "Title: Soil survey",
    card: card({
      date: "2021",
      places: ["South plain"],
      organizations: [
        { name: "Field Lab", role: "author" },
        { name: "Seed Bank", role: "source" },
      ],
      samples: [{ group: "farm plots", count: null }],
    }),
  },
  {
    id: "doc_review",
    source_uri: "s3://bucket/farms/review.pdf",
    folder: "farms/review",
    summary: "Title: Review",
    card: card({ date: "2020-03-01", date_source: "file_name", organizations: [{ name: "Seed Bank", role: "author" }] }),
  },
  { id: "doc_old", source_uri: "s3://bucket/misc/notes.txt", summary: "Title: Notes from Field Lab" },
]);

describe("parseRecord", () => {
  it("reads a card's typed fields from JSON text or an object, and nothing from anything else", () => {
    const record = parseRecord('{"date": "2020-09-14T00:00", "organizations": [{"name": "Field Lab", "role": "author"}, "Old Style"], "samples": [{"group": "farmers", "count": 4}]}');
    expect(record?.date).toBe("2020-09-14");
    expect(record?.organizations).toEqual([
      { name: "Field Lab", role: "author" },
      { name: "Old Style", role: "other" },
    ]);
    // A card written before dates recorded their source has a date of unknown source.
    expect(record?.dateSource).toBe("unknown");
    expect(renderRecord(record!)).toBe("dated 2020-09-14 (source not recorded); prepared by Field Lab; sample: farmers (4)");
    expect(parseRecord({ date: "September 2020" })?.date).toBe("");
    expect(parseRecord({ date: "2024", date_source: "period_label" })?.dateSource).toBe("period_label");
    expect(parseRecord({ date: "", date_source: "document" })?.dateSource).toBe("");
    expect(parseRecord("not json")).toBeNull();
    expect(parseRecord(null)).toBeNull();
  });
});

describe("queryCatalogue", () => {
  it("counts an organization named with and without its descriptor once", () => {
    const named = (id: string, name: string) => ({ id, source_uri: `s3://bucket/${id}.pdf`, card: card({ organizations: [{ name, role: "author" }] }) });
    const byAuthor = queryCatalogue(dataset([named("a", "Acme"), named("b", "Acme Research"), named("c", "Acme Research"), named("d", "Bolt")]), {}, "author");
    expect(byAuthor.groups?.map((group) => [group.value, group.documents.length])).toEqual([
      ["Acme Research", 3],
      ["Bolt", 1],
    ]);
    expect(byAuthor.groups?.[0]?.variants).toEqual([
      { value: "Acme Research", documents: 2 },
      { value: "Acme", documents: 1 },
    ]);
  });

  it("counts every variant of one organization's name together and shows each", () => {
    const named = (id: string, ...names: string[]) => ({
      id,
      source_uri: `s3://bucket/${id}.pdf`,
      card: card({ organizations: names.map((name) => ({ name, role: "author" })) }),
    });
    const result = queryCatalogue(
      dataset([
        named("a", "Acme"),
        named("b", "Acme"),
        named("c", "Acme UK"),
        named("d", "Acme Research Ltd"),
        named("e", "Acme (Data team)"),
        named("f", "Acme Health \u2013 Panel team"),
        named("g", "Acme Field Services", "Acme"),
        named("h", "Delta Health"),
        named("i", "Delta Research"),
        named("j", "Global Health"),
        named("k", "Global Research"),
        named("l", "Bolt"),
      ]),
      {},
      "author",
    );
    expect(result.groups?.map((group) => [group.value, group.documents.length])).toEqual([
      ["Acme", 7],
      ["Delta Health", 2],
      ["Bolt", 1],
      ["Global Health", 1],
      ["Global Research", 1],
    ]);
    expect(result.groups?.[0]?.variants.map((variant) => `${variant.value} (${variant.documents})`)).toEqual([
      "Acme (3)",
      "Acme UK (1)",
      "Acme Research Ltd (1)",
      "Acme (Data team) (1)",
      "Acme Health \u2013 Panel team (1)",
      "Acme Field Services (1)",
    ]);
    const text = renderCatalogueQuery(result, "author");
    expect(text).toContain("- Acme: 7 (a.pdf; b.pdf; c.pdf; d.pdf; e.pdf; f.pdf; g.pdf)");
    expect(text).toContain("  counted together as Delta Health (1); Delta Research (1)");
    expect(text).not.toContain("counted together as Bolt");
  });

  it("keeps to dates the documents state when asked, and says how many records do not say", () => {
    const stated = queryCatalogue(graph, { fromYear: 2020, toYear: 2021, statedDate: true });
    expect(stated.matches.map((match) => match.card.documentId)).toEqual(["doc_orchard"]);
    // doc_soil's record gives no source for its date; doc_review's date is from its file name.
    expect(stated.unknownDateSource).toBe(1);
    expect(renderCatalogueQuery(stated).split("\n")[0]).toBe(
      "1 of 4 documents match, in 1 folder. 1 documents have no record and match only by text. 1 more match all else but their records do not say where their date comes from; read them to see whether they state it.",
    );
    expect(queryCatalogue(graph, { fromYear: 2020, toYear: 2021 }).matches).toHaveLength(3);
  });

  it("counts the documents an organization prepared, not those that only cite it", () => {
    const result = queryCatalogue(graph, { organizations: ["Seed Bank"], role: "author" });
    expect(result.matches.map((match) => match.card.documentId)).toEqual(["doc_review"]);
    expect(result.withoutRecord).toBe(1);
  });

  it("groups by author with spellings of one name together, and filters by year, place and sample", () => {
    const byAuthor = queryCatalogue(graph, {}, "author");
    expect(byAuthor.groups?.map((group) => [group.value, group.documents.length])).toEqual([
      ["Field Lab Ltd", 2],
      ["Seed Bank", 1],
    ]);
    expect(queryCatalogue(graph, { fromYear: 2020, toYear: 2020 }).matches).toHaveLength(2);
    expect(queryCatalogue(graph, { places: ["north"] }).matches.map((match) => match.card.documentId)).toEqual(["doc_orchard"]);
    expect(queryCatalogue(graph, { samples: ["plots"] }).matches.map((match) => match.card.documentId)).toEqual(["doc_soil"]);
    // A document without a record matches on its text only.
    expect(queryCatalogue(graph, { text: "Field Lab notes" }).matches.map((match) => match.card.documentId)).toContain("doc_old");
  });

  it("renders the counts first, then each document's record", () => {
    const text = renderCatalogueQuery(queryCatalogue(graph, { fromYear: 2020, toYear: 2020 }, "author"), "author");
    expect(text.split("\n")[0]).toBe("2 of 4 documents match, in 2 folders. 1 documents have no record and match only by text.");
    expect(text).toContain("- Field Lab Ltd: 1 (orchard-trial.pdf)");
    expect(text).toContain(
      "dated 2020-09 (stated in the document); report; prepared by Field Lab Ltd; for Valley Growers; covers North valley; sample: orchard owners (12)",
    );
    expect(text).toContain("dated 2020-03-01 (from the file name); report; prepared by Seed Bank");
  });
});

describe("renderFindings with records", () => {
  it("puts each document's record under its heading", () => {
    const text = renderFindings([
      {
        documentId: "doc_orchard",
        documentName: "Orchard trial",
        record: "dated 2020-09; prepared by Field Lab",
        relevant: true,
        answer: "Yield rose 12%.",
        facts: [],
      },
    ]);
    expect(text).toContain("## Orchard trial (doc_orchard)\nRecord: dated 2020-09; prepared by Field Lab\nYield rose 12%.");
  });
});

describe("recordedRole", () => {
  it("lists the documents whose records say who prepared them, and says what else counts", () => {
    const text = recordedRole(graph, { organizations: ["Field Lab"], role: "author" });
    expect(text?.split("\n")).toEqual([
      "By their records, 2 documents are prepared by Field Lab:",
      "1. orchard-trial.pdf [folder farms/trial]",
      "2. soil-survey.pdf [folder farms/soil]",
      "Count another document as prepared by Field Lab only where a quote from it says so; a reading that says so without such a quote is not enough.",
    ]);
    expect(recordedRole(graph, { organizations: ["Valley Growers"], role: "commissioner" })).toContain("1 document is made for Valley Growers:");
  });

  it("says nothing without an organization in a role it counts, or a record that matches", () => {
    expect(recordedRole(graph, { organizations: ["Field Lab"], role: null })).toBeNull();
    expect(recordedRole(graph, { organizations: ["Seed Bank"], role: "source" })).toBeNull();
    expect(recordedRole(graph, { organizations: ["Harbour Board"], role: "author" })).toBeNull();
  });
});

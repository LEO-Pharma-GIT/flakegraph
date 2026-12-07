import { describe, expect, it } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import { attachDataTableRows } from "../graph-retrieval";
import { dataTableLinks, nameWords } from "./data-links";
import { dataTableOverview, dataTableReminder, dataTablesNamed, findDataColumns, graphDataTables } from "./data-tables";
import { createAskTools } from "./tools";

/** An invented graph: a raw data export, the reports of its study, and others. */
function dataset(): GraphDataset {
  const documents = [
    { file_id: "raw", folder: "900100 Raw Data Zentrix", source_uri: "file:///corpus/900100%20Raw%20Data%20Zentrix/Zentrix_raw%20data.xlsx", kind: "dataset" },
    { file_id: "uk", folder: "800201 Zentrix ATU UK", source_uri: "file:///corpus/800201%20Zentrix%20ATU%20UK/Zentrix%20ATU%20UK%20report.pptx" },
    { file_id: "fr", folder: "800202 Zentrix ATU FR", source_uri: "file:///corpus/800202%20Zentrix%20ATU%20FR/Zentrix%20ATU%20FR%20report.pptx" },
    ...Array.from({ length: 20 }, (_, index) => ({
      file_id: `other${index}`,
      folder: `7000${index} Brand${index} tracking`,
      source_uri: `file:///corpus/7000${index}%20Brand${index}%20tracking/Brand${index}%20report.pptx`,
    })),
  ];
  const graph = {
    documents,
    nodes: [
      { id: "n-de", name: "Germany", type: "Country" },
      { id: "n-z", name: "Zentrix", type: "Product", aliases: ["zentrix tablets"] },
      { id: "n-uk", name: "UK", type: "Country" },
    ],
    edges: [],
    chunks: [],
    evidence: [],
    communities: [],
  } as unknown as GraphDataset;
  attachDataTableRows(graph, {
    tables: [{ id: "t1", file_id: "raw", document_id: "raw", name: "Answers", row_count: 3 }],
    columns: [
      { id: "c0", table_id: "t1", position: 0, name: "country", type: "number", role: "dimension", value_labels_json: '{"1":"Germany","2":"UK"}', profile_json: "{}" },
      { id: "c1", table_id: "t1", position: 1, name: "brand", type: "text", role: "dimension", profile_json: '{"answered":3,"top":[["Zentrix",2],["Other",1]]}' },
    ],
    values: { segments: async () => [] },
  });
  return graph;
}

describe("data table links", () => {
  it("links a data export to the documents that share its distinctive name words", () => {
    const graph = dataset();
    const data = graphDataTables(graph)!;

    expect(data.links.documents.get("t1")).toEqual(expect.arrayContaining(["uk", "fr"]));
    expect(data.links.documents.get("t1")).not.toContain("other3");
  });

  it("links the graph entities its values name, leaving out names too short to stand alone", () => {
    const data = graphDataTables(dataset())!;

    const names = (data.links.entities.get("t1") ?? []).map((entity) => entity.name).sort();
    expect(names).toEqual(["Germany", "Zentrix"]);
  });

  it("names its study's documents and entities where the table is listed, and only counts them in the overview", () => {
    const data = graphDataTables(dataset())!;
    const text = findDataColumns(data, { query: "country" }).text;

    expect(text).toContain("Documents of the same study or subject (2)");
    expect(text).toContain("Graph entities its values or columns name:");
    expect(dataTableOverview(data)).toContain("Linked to 2 documents of the same study or subject and 2 graph entities its values name (findDataColumns names them).");
  });

  it("gives the caller the ids of its study's documents where the table is listed", async () => {
    const options = { toolCallId: "t", messages: [], context: {} };
    const listed = (await createAskTools({ dataset: dataset() }).findDataColumns.execute!({ query: "country" }, options)) as { linkedDocumentIds?: string[] };
    expect([...(listed.linkedDocumentIds ?? [])].sort()).toEqual(["fr", "uk"]);
  });

  it("names no linked document outside the asker's scope, and no entity", () => {
    const text = findDataColumns(graphDataTables(dataset())!, { query: "country", documentIds: ["raw", "uk"] }).text;

    expect(text).toContain("Documents of the same study or subject (1)");
    expect(text).not.toContain("FR report");
    expect(text).not.toContain("Graph entities");
  });

  it("reminds of a table when a document of its study is read", () => {
    const data = graphDataTables(dataset())!;

    const read = [{ toolName: "readEachDocument", output: { documentIds: ["uk"], text: "n = 30" } }];

    // For a question about numbers only: a question about themes is not sent to the data.
    const named = dataTablesNamed(data, read, undefined, { quantitative: true });
    expect(named.map((table) => table.id)).toEqual(["t1"]);
    expect(dataTablesNamed(data, read)).toEqual([]);
    expect(dataTableReminder(named, data)).toContain("compute it from the table too and give both");
    expect(dataTablesNamed(data, [{ toolName: "readEachDocument", output: { documentIds: ["other3"] } }], undefined, { quantitative: true })).toEqual([]);
    // A document a step only considered was not read.
    const considered = [{ toolName: "readEachDocument", output: { selection: { candidateIds: ["uk"] }, documentIds: [] } }];
    expect(dataTablesNamed(data, considered, undefined, { quantitative: true })).toEqual([]);
  });

  it("keeps the words and codes of names, not generic words or years", () => {
    expect([...nameWords("500500 - Raw Data Zentrix/Summarised_raw data 2024")].sort()).toEqual(["500500", "zentrix"]);
    expect([...nameWords("Rohdaten Ergebnisse Bericht")]).toEqual([]);
  });

  it("links nothing in a graph without documents", () => {
    const empty = { documents: [], nodes: [] } as unknown as GraphDataset;

    expect(dataTableLinks(empty, []).documents.size).toBe(0);
  });
});

describe("link precision", () => {
  function graph(documents: Record<string, unknown>[], nodes: Record<string, unknown>[] = [], labels = "{}"): GraphDataset {
    const dataset = { documents, nodes, edges: [], chunks: [], evidence: [], communities: [] } as unknown as GraphDataset;
    attachDataTableRows(dataset, {
      tables: [{ id: "t1", file_id: "f-raw", document_id: "f-raw", name: "Answers", row_count: 1 }],
      columns: [{ id: "c0", table_id: "t1", position: 0, name: "answer", type: "number", role: "dimension", value_labels_json: labels, profile_json: "{}" }],
      values: { segments: async () => [] },
    });
    return dataset;
  }
  const filler = Array.from({ length: 30 }, (_, index) => ({ id: `d${index}`, file_id: `f${index}`, folder: `Brand${index} study`, source_uri: `file:///c/Brand${index}%20study/Brand${index}%20deck.pptx` }));

  it("links by the id the graph gives a document, as Snowflake's hashed ids", () => {
    const data = graphDataTables(
      graph([
        { id: "document_aa", file_id: "f-raw", folder: "4711 Raw", source_uri: "file:///c/4711%20Raw/export.xlsx", kind: "dataset" },
        { id: "document_bb", file_id: "f-rep", folder: "4711 Report", source_uri: "file:///c/4711%20Report/deck.pptx" },
        ...filler,
      ]),
    )!;

    // The study code links them; the link names the graph's id for the report.
    expect(data.tables[0]!.documentId).toBe("document_aa");
    expect(data.links.documents.get("t1")).toEqual(["document_bb"]);
  });

  it("links, in a graph of few folders, the documents naming the product its file is named for", () => {
    const folder = (name: string, file: string, kind?: string) => ({
      id: file,
      file_id: file,
      folder: name,
      source_uri: `file:///c/${encodeURIComponent(name)}/${encodeURIComponent(file)}`,
      ...(kind ? { kind } : {}),
    });
    const data = graphDataTables(
      graph([
        { ...folder("900100 Raw Data Zentrix", "Zentrix_raw data.xlsx", "dataset"), id: "f-raw", file_id: "f-raw" },
        folder("800201 Zentrix ATU UK", "Zentrix UK pre-launch.pptx"),
        folder("800202 Zentrix ATU FR", "Zentrix FR wave 2.pptx"),
        folder("800203 Zentrix ATU IT", "Zentrix IT.pptx"),
        folder("900200 Raw Data Brandy", "Brandy_raw data.xlsx", "dataset"),
        folder("800301 Brandy ATU", "Brandy ATU.pptx"),
      ]),
    )!;

    expect(data.links.documents.get("t1")).toEqual(["Zentrix FR wave 2.pptx", "Zentrix IT.pptx", "Zentrix UK pre-launch.pptx"]);

    // A table whose subject no other document names is linked by no study type it shares.
    const other = graphDataTables(
      graph([
        { ...folder("900200 Raw Data Brandy", "Brandy ATU_raw data.xlsx", "dataset"), id: "f-raw", file_id: "f-raw" },
        folder("800201 Zentrix ATU UK", "Zentrix UK.pptx"),
        folder("800202 Zentrix ATU FR", "Zentrix FR.pptx"),
        folder("800203 Zentrix report", "Zentrix IT.pptx"),
      ]),
    )!;
    expect(other.links.documents.get("t1")).toEqual([]);
  });

  it("is not linked by a shared category folder, nor to other data files", () => {
    const data = graphDataTables(
      graph([
        { id: "f-raw", file_id: "f-raw", folder: "Archive/Raw exports", source_uri: "file:///c/Archive/Raw%20exports/zentrix.xlsm", kind: "dataset" },
        { id: "f-other", file_id: "f-other", folder: "Archive/Raw exports", source_uri: "file:///c/Archive/Raw%20exports/brandx.xlsm", kind: "dataset" },
        { id: "f-a", file_id: "f-a", folder: "Archive/Old decks", source_uri: "file:///c/Archive/Old%20decks/brandy.pptx" },
        ...filler,
      ]),
    )!;

    expect(data.links.documents.get("t1")).toEqual([]);
  });

  it("names no entity for an answer any survey has, nor one many tables label", () => {
    const data = graphDataTables(
      graph(filler, [
        { id: "n1", name: "Yes", type: "Concept" },
        { id: "n2", name: "Female", type: "Concept" },
        { id: "n3", name: "Zentrix", type: "Product", degree: 9 },
      ], '{"1":"Yes","2":"Female","3":"Zentrix"}'),
    )!;

    expect((data.links.entities.get("t1") ?? []).map((entity) => entity.name)).toEqual(["Zentrix"]);
  });
});

import { describe, expect, it } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import { attachDataTableRows } from "../graph-retrieval";
import { dataTableLinks, nameWords } from "./data-links";
import { dataTableReminder, dataTablesNamed, findDataColumns, graphDataTables } from "./data-tables";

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

  it("names its study's documents and entities where the table is listed", () => {
    const text = findDataColumns(graphDataTables(dataset())!, { query: "country" }).text;

    expect(text).toContain("Documents of the same study or subject (2)");
    expect(text).toContain("Graph entities its values or columns name: Germany (Country); Zentrix (Product)");
  });

  it("reminds of a table when a document of its study is read", () => {
    const data = graphDataTables(dataset())!;

    const named = dataTablesNamed(data, [{ toolName: "readEachDocument", output: { documentIds: ["uk"], text: "n = 30" } }]);

    expect(named.map((table) => table.id)).toEqual(["t1"]);
    expect(dataTableReminder(named, data)).toContain("compute it from the table too and give both");
    expect(dataTablesNamed(data, [{ toolName: "readEachDocument", output: { documentIds: ["other3"] } }])).toEqual([]);
  });

  it("keeps only distinctive words of names", () => {
    expect([...nameWords("500500 - Raw Data Anzupgo/Summarised_raw data.xlsx")]).toEqual(["anzupgo"]);
  });

  it("links nothing in a graph without documents", () => {
    const empty = { documents: [], nodes: [] } as unknown as GraphDataset;

    expect(dataTableLinks(empty, []).documents.size).toBe(0);
  });
});

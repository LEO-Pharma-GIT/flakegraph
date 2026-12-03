import { describe, expect, it } from "vitest";
import {
  DataQueryError,
  dataTablesFromRows,
  findDataColumns,
  queryDataTable,
  renderDataResult,
  type DataTables,
} from "./data-tables";

// A small invented survey: region (coded), a ticked option, a count, a weight.
const REGION = [1, 1, 2, 2, 2, 3, null, 1];
const TICKED = [1, null, 1, 1, null, null, 1, null];
const VISITS = [10, 20, 30, 40, 50, 60, 70, 80];
const WEIGHT = [1, 1, 1, 1, 2, 2, 1, 1];

function survey(weighted = false): DataTables {
  const tables = [
    { id: "t1", file_id: "f1", document_id: "f1", name: "Answers", row_count: 8, codebook: "Codes" },
  ];
  const column = (position: number, name: string, role: string, values: unknown[], extra: Record<string, unknown> = {}) => ({
    id: `c${position}`,
    table_id: "t1",
    position,
    name,
    type: "number",
    role,
    values_json: JSON.stringify(values),
    value_labels_json: JSON.stringify(extra.labels ?? {}),
    label: extra.label ?? null,
    question: extra.question ?? null,
    group_name: null,
  });
  const columns = [
    column(0, "region", "dimension", REGION, { labels: { "1": "North", "2": "South", "3": "East" }, label: "Region" }),
    column(1, "Q5_alpha", "flag", TICKED, { labels: { "1": "Product Alpha" }, label: "Product Alpha", question: "Which products do you recommend?" }),
    column(2, "visits", "measure", VISITS, { question: "How many visits did you make last month?" }),
    ...(weighted ? [column(3, "weight", "weight", WEIGHT)] : []),
  ];
  return dataTablesFromRows(tables, columns)!;
}

describe("data tables", () => {
  it("finds the columns a question names, with their codes", () => {
    const { text, tables } = findDataColumns(survey(), { query: "recommend product alpha" });

    expect(tables.map((table) => table.id)).toEqual(["t1"]);
    expect(text.split("\n")[1]).toContain("Q5_alpha [flag]");
    expect(text).toContain("labels from codebook");
  });

  it("counts rows per group, leaving rows without a group value out", () => {
    const result = queryDataTable(survey(), { table: "Answers", measure: "count", groupBy: ["region"] });

    expect(result.rows.map((row) => [row.group.region, row.result])).toEqual([
      ["East (3)", 1],
      ["North (1)", 3],
      ["South (2)", 3],
    ]);
    expect(result.notes.join(" ")).toContain("1 rows have no value for region");
  });

  it("shares a ticked option over every row, and a coded answer over those who answered", () => {
    const ticked = queryDataTable(survey(), { table: "t1", measure: "share", columns: ["Q5_alpha"] });
    expect(ticked.rows[0]).toMatchObject({ result: 0.5, count: 4, n: 8, share: true });

    const south = queryDataTable(survey(), { table: "t1", measure: "share", columns: ["region"], values: ["south"] });
    expect(south.rows[0]).toMatchObject({ count: 3, n: 7 });
    expect(south.rows[0]!.result).toBeCloseTo(3 / 7);
  });

  it("filters by label and computes means and medians", () => {
    const north = queryDataTable(survey(), {
      table: "t1",
      measure: "mean",
      columns: ["visits"],
      filters: [{ column: "Region", op: "in", values: ["North"] }],
    });
    expect(north.rows[0]).toMatchObject({ result: (10 + 20 + 80) / 3, n: 3 });

    const median = queryDataTable(survey(), { table: "t1", measure: "median", columns: ["visits"] });
    expect(median.rows[0]!.result).toBe(40);
  });

  it("weights rows by the table's weight column unless told not to", () => {
    const weighted = queryDataTable(survey(true), { table: "t1", measure: "share", columns: ["Q5_alpha"] });
    // Ticked rows weigh 1+1+1+1 = 4 of a total weight of 10.
    expect(weighted.rows[0]).toMatchObject({ result: 0.4, n: 8, weightedN: 10 });
    expect(weighted.definition).toContain("weighted by weight");

    const plain = queryDataTable(survey(true), { table: "t1", measure: "share", columns: ["Q5_alpha"], weighted: false });
    expect(plain.rows[0]!.result).toBe(0.5);
  });

  it("gives a column's distribution with labels, largest first", () => {
    const result = queryDataTable(survey(), { table: "t1", measure: "distribution", columns: ["region"] });

    expect(result.rows.map((row) => row.value)).toEqual(["North (1)", "South (2)", "East (3)"]);
    expect(renderDataResult(result)).toContain("region | North (1): 42.86% (3 of n = 7)");
  });

  it("says what is wrong with a query it cannot run", () => {
    expect(() => queryDataTable(survey(), { table: "Nope", measure: "count" })).toThrow(DataQueryError);
    expect(() => queryDataTable(survey(), { table: "t1", measure: "mean", columns: ["missing"] })).toThrow(/no column "missing"/);
    expect(() => queryDataTable(survey(), { table: "t1", measure: "share", columns: ["region"] })).toThrow(/needs the values/);
  });

  it("keeps a document's tables out of a question scoped to other documents", () => {
    expect(() => queryDataTable(survey(), { table: "t1", measure: "count" }, ["other"])).toThrow(DataQueryError);
    expect(findDataColumns(survey(), { query: "region", documentIds: ["other"] }).tables).toEqual([]);
  });
});

describe("share bases", () => {
  it("shares a ticked option that also records 0s among those who answered", () => {
    const data = dataTablesFromRows(
      [{ id: "t", file_id: "f", document_id: "f", name: "Answers", row_count: 4 }],
      [{ id: "c", table_id: "t", position: 0, name: "asked", type: "number", role: "flag", values_json: "[1, 0, null, 1]" }],
    )!;

    const result = queryDataTable(data, { table: "t", measure: "share", columns: ["asked"] });

    expect(result.rows[0]).toMatchObject({ count: 2, n: 3 });
    expect(result.definition).toContain("base: rows that answered");
    expect(result.notes.join(" ")).toContain("1 of 4 rows have no value");
  });
});

describe("column search", () => {
  it("finds a column by a word inside its name", () => {
    const data = dataTablesFromRows(
      [{ id: "t", file_id: "f", document_id: "f", name: "Answers", row_count: 1 }],
      [{ id: "c", table_id: "t", position: 0, name: "MRK_QCountry", type: "number", role: "dimension", values_json: "[1]" }],
    )!;

    expect(findDataColumns(data, { query: "country" }).text).toContain("MRK_QCountry");
  });
});

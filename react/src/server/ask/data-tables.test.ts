import { describe, expect, it } from "vitest";
import type { DataValueSource } from "../graph-retrieval";
import {
  DataQueryError,
  dataTablesFromRows,
  findDataColumns,
  queryDataTable,
  renderDataResult,
  type DataTables,
  type DataValue,
} from "./data-tables";

// A small invented survey: region (coded), a ticked option, a count, a weight.
const REGION = [1, 1, 2, 2, 2, 3, null, 1];
const TICKED = [1, null, 1, 1, null, null, 1, null];
const VISITS = [10, 20, 30, 40, 50, 60, 70, 80];
const WEIGHT = [1, 1, 1, 1, 2, 2, 1, 1];

/** A value source holding each column's values in one segment, recording which columns are read. */
function memorySource(values: Record<string, DataValue[]>, read: string[][] = []): DataValueSource {
  return {
    async segments(columnIds) {
      read.push([...columnIds]);
      return columnIds
        .filter((id) => values[id])
        .map((id) => ({ columnId: id, rowStart: 0, valuesJson: JSON.stringify(values[id]) }));
    },
  };
}

/** A column's stored profile, as ingestion computes it. */
function profileOf(values: DataValue[]): string {
  const present = values.filter((value) => value !== null);
  const numbers = present.filter((value): value is number => typeof value === "number");
  const counts = new Map<string, number>();
  for (const value of present) counts.set(String(value), (counts.get(String(value)) ?? 0) + 1);
  return JSON.stringify({
    answered: present.length,
    numbers: numbers.length,
    distinct: counts.size,
    zeros: numbers.includes(0),
    min: numbers.length ? Math.min(...numbers) : null,
    max: numbers.length ? Math.max(...numbers) : null,
    mean: numbers.length ? numbers.reduce((a, b) => a + b, 0) / numbers.length : null,
    top: [...counts].sort((a, b) => b[1] - a[1]).slice(0, 12),
  });
}

interface ColumnSpec {
  id: string;
  name: string;
  role: string;
  values: DataValue[];
  labels?: Record<string, string>;
  label?: string;
  question?: string;
}

/** Data tables of one table "t1" from its columns, values kept in a memory source. */
function tables(rowCount: number, specs: ColumnSpec[], read: string[][] = []): DataTables {
  return dataTablesFromRows(
    [{ id: "t1", file_id: "f1", document_id: "f1", name: "Answers", row_count: rowCount, codebook: "Codes" }],
    specs.map((spec, position) => ({
      id: spec.id,
      table_id: "t1",
      position,
      name: spec.name,
      type: "number",
      role: spec.role,
      label: spec.label ?? null,
      question: spec.question ?? null,
      group_name: null,
      value_labels_json: JSON.stringify(spec.labels ?? {}),
      profile_json: profileOf(spec.values),
    })),
    memorySource(Object.fromEntries(specs.map((spec) => [spec.id, spec.values])), read),
  )!;
}

function survey(weighted = false, read: string[][] = []): DataTables {
  return tables(
    8,
    [
      { id: "c0", name: "region", role: "dimension", values: REGION, labels: { "1": "North", "2": "South", "3": "East" }, label: "Region" },
      {
        id: "c1",
        name: "Q5_alpha",
        role: "flag",
        values: TICKED,
        labels: { "1": "Product Alpha" },
        label: "Product Alpha",
        question: "Which products do you recommend?",
      },
      { id: "c2", name: "visits", role: "measure", values: VISITS, question: "How many visits did you make last month?" },
      ...(weighted ? [{ id: "c3", name: "weight", role: "weight", values: WEIGHT }] : []),
    ],
    read,
  );
}

describe("data tables", () => {
  it("finds the columns a question names, with their codes, without reading values", () => {
    const read: string[][] = [];
    const { text, tables: found } = findDataColumns(survey(false, read), { query: "recommend product alpha" });

    expect(found.map((table) => table.id)).toEqual(["t1"]);
    expect(text.split("\n")[1]).toContain("Q5_alpha [flag]");
    expect(text).toContain("answered by 4 of 8 rows");
    expect(text).toContain("labels from codebook");
    expect(read).toEqual([]);
  });

  it("lists a column's few values, and describes one of many by its stored range", () => {
    expect(findDataColumns(survey(), { query: "visits" }).text).toContain("values: 10, 20, 30, 40, 50, 60, 70, 80");

    const spread = tables(20, [{ id: "c", name: "minutes", role: "measure", values: Array.from({ length: 20 }, (_, row) => row + 1) }]);
    expect(findDataColumns(spread, { query: "minutes" }).text).toContain("min 1, max 20, mean 10.5");
  });

  it("counts rows per group, leaving rows without a group value out", async () => {
    const result = await queryDataTable(survey(), { table: "Answers", measure: "count", groupBy: ["region"] });

    expect(result.rows.map((row) => [row.group.region, row.result])).toEqual([
      ["East (3)", 1],
      ["North (1)", 3],
      ["South (2)", 3],
    ]);
    expect(result.notes.join(" ")).toContain("1 rows have no value for region");
  });

  it("shares a ticked option over every row, and a coded answer over those who answered", async () => {
    const ticked = await queryDataTable(survey(), { table: "t1", measure: "share", columns: ["Q5_alpha"] });
    expect(ticked.rows[0]).toMatchObject({ result: 0.5, count: 4, n: 8, share: true });

    const south = await queryDataTable(survey(), { table: "t1", measure: "share", columns: ["region"], values: ["south"] });
    expect(south.rows[0]).toMatchObject({ count: 3, n: 7 });
    expect(south.rows[0]!.result).toBeCloseTo(3 / 7);
  });

  it("filters by label and computes means and medians", async () => {
    const north = await queryDataTable(survey(), {
      table: "t1",
      measure: "mean",
      columns: ["visits"],
      filters: [{ column: "Region", op: "in", values: ["North"] }],
    });
    expect(north.rows[0]).toMatchObject({ result: (10 + 20 + 80) / 3, n: 3 });

    const median = await queryDataTable(survey(), { table: "t1", measure: "median", columns: ["visits"] });
    expect(median.rows[0]!.result).toBe(40);
  });

  it("weights rows by the table's weight column unless told not to", async () => {
    const weighted = await queryDataTable(survey(true), { table: "t1", measure: "share", columns: ["Q5_alpha"] });
    // Ticked rows weigh 1+1+1+1 = 4 of a total weight of 10.
    expect(weighted.rows[0]).toMatchObject({ result: 0.4, n: 8, weightedN: 10 });
    expect(weighted.definition).toContain("weighted by weight");

    const plain = await queryDataTable(survey(true), { table: "t1", measure: "share", columns: ["Q5_alpha"], weighted: false });
    expect(plain.rows[0]!.result).toBe(0.5);
  });

  it("gives a column's distribution with labels, largest first", async () => {
    const result = await queryDataTable(survey(), { table: "t1", measure: "distribution", columns: ["region"] });

    expect(result.rows.map((row) => row.value)).toEqual(["North (1)", "South (2)", "East (3)"]);
    expect(renderDataResult(result)).toContain("region | North (1): 42.86% (3 of n = 7)");
  });

  it("says what is wrong with a query it cannot run", async () => {
    await expect(queryDataTable(survey(), { table: "Nope", measure: "count" })).rejects.toThrow(DataQueryError);
    await expect(queryDataTable(survey(), { table: "t1", measure: "mean", columns: ["missing"] })).rejects.toThrow(/no column "missing"/);
    await expect(queryDataTable(survey(), { table: "t1", measure: "share", columns: ["region"] })).rejects.toThrow(/needs the values/);
  });

  it("keeps a document's tables out of a question scoped to other documents", async () => {
    await expect(queryDataTable(survey(), { table: "t1", measure: "count" }, ["other"])).rejects.toThrow(DataQueryError);
    expect(findDataColumns(survey(), { query: "region", documentIds: ["other"] }).tables).toEqual([]);
  });
});

describe("reading values", () => {
  it("reads only the columns a query uses, and each once", async () => {
    const read: string[][] = [];
    const data = survey(true, read);

    await queryDataTable(data, { table: "t1", measure: "mean", columns: ["visits"], groupBy: ["region"] });
    await queryDataTable(data, { table: "t1", measure: "sum", columns: ["visits"] });

    // The weight column counts too; the second query needs nothing new.
    expect(read.map((ids) => [...ids].sort())).toEqual([["c0", "c2", "c3"]]);
  });

  it("puts each segment's values at the rows it starts from", async () => {
    const data = dataTablesFromRows(
      [{ id: "t", file_id: "f", document_id: "f", name: "Answers", row_count: 5 }],
      [{ id: "c", table_id: "t", position: 0, name: "visits", type: "number", role: "measure", profile_json: profileOf([1, 2, 3, 4, 5]) }],
      {
        async segments() {
          // Stored in two segments, read back in either order.
          return [
            { columnId: "c", rowStart: 3, valuesJson: "[4, 5]" },
            { columnId: "c", rowStart: 0, valuesJson: "[1, 2, 3]" },
          ];
        },
      },
    )!;

    const result = await queryDataTable(data, { table: "t", measure: "median", columns: ["visits"], filters: [{ column: "visits", op: "between", min: 3 }] });

    expect(result.rows[0]).toMatchObject({ result: 4, n: 3 });
  });
});

describe("share bases", () => {
  it("shares a ticked option that also records 0s among those who answered", async () => {
    const data = tables(4, [{ id: "c", name: "asked", role: "flag", values: [1, 0, null, 1] }]);

    const result = await queryDataTable(data, { table: "t1", measure: "share", columns: ["asked"] });

    expect(result.rows[0]).toMatchObject({ count: 2, n: 3 });
    expect(result.definition).toContain("base: rows that answered");
    expect(result.notes.join(" ")).toContain("1 of 4 rows have no value");
  });
});

describe("column search", () => {
  it("finds a column by a word inside its name", () => {
    const data = tables(1, [{ id: "c", name: "MRK_QCountry", role: "dimension", values: [1] }]);

    expect(findDataColumns(data, { query: "country" }).text).toContain("MRK_QCountry");
  });
});

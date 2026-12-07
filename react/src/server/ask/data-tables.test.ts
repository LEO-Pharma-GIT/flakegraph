import { describe, expect, it } from "vitest";
import type { DataValueSource } from "../graph-retrieval";
import {
  DataQueryError,
  DataValuesMissingError,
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
function profileOf(values: DataValue[], spellings?: Record<string, string[]>): string {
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
    ...(spellings ? { spellings } : {}),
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
  spellings?: Record<string, string[]>;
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
      profile_json: profileOf(spec.values, spec.spellings),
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

    // Groups in the order of their codes.
    expect(result.rows.map((row) => [row.group.region, row.result])).toEqual([
      ["North (1)", 3],
      ["South (2)", 3],
      ["East (3)", 1],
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

    // Eight values: the median is midway between the middle two.
    const median = await queryDataTable(survey(), { table: "t1", measure: "median", columns: ["visits"] });
    expect(median.rows[0]!.result).toBe(45);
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
    expect(renderDataResult(result)).toContain("region | North (1): 42.86% (3 of n = 7; 37.5% of all 8)");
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
  it("finds a table by the SQL name findDataColumns gives it", async () => {
    const data = tables(2, [{ id: "c", name: "visits", role: "measure", values: [1, 2] }]);
    (data.tables[0] as { name: string }).name = "Visits (2024)";

    expect((await queryDataTable(data, { table: "visits_2024", measure: "sum", columns: ["visits"] })).rows[0]).toMatchObject({ result: 3 });
  });

  it("shares an option of a question not everyone was asked among those who ticked any option", async () => {
    const asked = "Which do you prescribe?";
    // Rows 4 and 5 were not asked: every option is blank.
    const data = tables(6, [
      { id: "a", name: "Q8_alpha", role: "flag", question: asked, values: [1, 1, null, 1, null, null] },
      { id: "b", name: "Q8_beta", role: "flag", question: asked, values: [null, 1, 1, null, null, null] },
      { id: "c", name: "Q9_alone", role: "flag", values: [1, null, null, null, null, 1] },
    ]);

    const share = await queryDataTable(data, { table: "t1", measure: "share", columns: ["Q8_alpha"] });
    expect(share.rows[0]).toMatchObject({ count: 3, n: 4 });
    expect(share.definition).toContain("base: rows asked the question (any option ticked)");
    expect(share.notes.join(" ")).toContain("2 rows ticked none of the options");
    // An option alone is still a share of every row; a base given is kept.
    expect((await queryDataTable(data, { table: "t1", measure: "share", columns: ["Q9_alone"] })).rows[0]).toMatchObject({ count: 2, n: 6 });
    expect((await queryDataTable(data, { table: "t1", measure: "share", columns: ["Q8_alpha"], base: "all" })).rows[0]).toMatchObject({ count: 3, n: 6 });
  });

  it("shares a ticked option that also records 0s among those who answered", async () => {
    const data = tables(4, [{ id: "c", name: "asked", role: "flag", values: [1, 0, null, 1] }]);

    const result = await queryDataTable(data, { table: "t1", measure: "share", columns: ["asked"] });

    expect(result.rows[0]).toMatchObject({ count: 2, n: 3 });
    expect(result.definition).toContain("base: rows that answered");
    expect(result.notes.join(" ")).toContain("asked: 1 rows have no value");

    // Asked for over every row, the share among those who answered is said beside it.
    const everyRow = await queryDataTable(data, { table: "t1", measure: "share", columns: ["asked"], base: "all" });
    expect(everyRow.rows[0]).toMatchObject({ count: 2, n: 4 });
    expect(everyRow.notes.join(" ")).toContain("of the 3 that answered it, 66.67% (2)");
  });
});

describe("malformed calls", () => {
  it("counts rows when a call gives no measure, and says so", async () => {
    const result = await queryDataTable(survey(), { table: "t1", groupBy: ["region"] });

    expect(result.rows.map((row) => [row.group.region, row.result])).toEqual([
      ["North (1)", 3],
      ["South (2)", 3],
      ["East (3)", 1],
    ]);
    expect(result.notes.join(" ")).toContain("No measure was given, so rows are counted");
  });

  it("answers a call it refuses with a valid call on the table", async () => {
    const sentence = "Share of respondents in the north who recommend Product Alpha, by region";
    const unknown = queryDataTable(survey(), { table: sentence, measure: "share" });
    await expect(unknown).rejects.toThrow(/table takes a table's id or name, not a description/);
    await expect(queryDataTable(survey(), { table: sentence, measure: "share" })).rejects.toThrow(
      'Tables here: t1 ("Answers"). A valid call: {"table":"t1","measure":"distribution","columns":["Q5_alpha"],"groupBy":["region"]}',
    );

    // A call on a known table that is wrong in form shows the same call, and the measures the table names.
    await expect(queryDataTable(survey(), { table: "t1", measure: "mean", columns: ["missing"] })).rejects.toThrow(/no column "missing"\. A valid call: \{"table":"t1"/);
    await expect(queryDataTable(survey(), { table: "t1", measure: "share", columns: ["region"] })).rejects.toThrow(/needs the values that count .* A valid call/);
    await expect(queryDataTable(survey(), { table: "t1", use: "anything" })).rejects.toThrow(/give measure instead of use\. A valid call/);
  });
});

describe("bases of a routed question", () => {
  // Rows 2 and 5 were routed past the question: they have no answer.
  const ROUTED = [1, 2, null, 2, 1, null, 2, 2];
  const GROUP = [7, 7, 7, 7, 9, 9, 9, 9];
  const routed = () =>
    tables(8, [
      { id: "g", name: "wave", role: "dimension", values: GROUP },
      { id: "q", name: "Q3", role: "dimension", values: ROUTED, labels: { "1": "Yes", "2": "No" } },
    ]);

  it("gives a share over the rows that answered and over every row in its group, and says why they differ", async () => {
    const share = await queryDataTable(routed(), { table: "t1", measure: "share", columns: ["Q3"], values: ["Yes"], groupBy: ["wave"] });

    expect(share.rows.map((row) => [row.group.wave, row.count, row.n, row.ofAll])).toEqual([
      ["7", 1, 3, { result: 0.25, n: 4 }],
      ["9", 1, 3, { result: 0.25, n: 4 }],
    ]);
    const text = renderDataResult(share);
    expect(text).toContain("- wave = 7 | Q3 | Yes (1): 33.33% (1 of n = 3; 25% of all 4)");
    expect(text).toContain("Q3: 2 rows have no value (not asked - routed past the question - or skipped)");
    expect(text).toContain("each share is over the rows that answered, then over all rows in its group. Report both.");

    const distribution = renderDataResult(await queryDataTable(routed(), { table: "t1", measure: "distribution", columns: ["Q3"] }));
    expect(distribution).toContain("Q3 | No (2): 66.67% (4 of n = 6; 50% of all 8)");
  });

  it("gives one base when every row answered, or the share is of every row", async () => {
    const answered = await queryDataTable(routed(), { table: "t1", measure: "share", columns: ["wave"], values: [7] });
    expect(answered.rows[0]!.ofAll).toBeUndefined();

    const everyRow = await queryDataTable(routed(), { table: "t1", measure: "share", columns: ["Q3"], values: ["Yes"], base: "all" });
    expect(everyRow.rows[0]).toMatchObject({ count: 2, n: 8 });
    expect(everyRow.rows[0]!.ofAll).toBeUndefined();
  });

  it("weighs the share of every row as it weighs the share", async () => {
    const data = tables(4, [
      { id: "q", name: "Q3", role: "dimension", values: [1, 2, null, 1], labels: { "1": "Yes", "2": "No" } },
      { id: "w", name: "weight", role: "weight", values: [1, 1, 2, 2] },
    ]);

    const share = await queryDataTable(data, { table: "t1", measure: "share", columns: ["Q3"], values: ["Yes"] });

    expect(share.rows[0]).toMatchObject({ result: 0.75, ofAll: { result: 0.5, n: 4, weightedN: 6 } });
    expect(renderDataResult(share)).toContain("75% (weighted 3 of 4; 2 of n = 3 rows; 50% of all weighted 6, 4 rows)");
  });
});

describe("column search", () => {
  it("keeps each table's codes under its own heading, and marks codes without labels", () => {
    const column = (id: string, table: string, labels: Record<string, string>) => ({
      id,
      table_id: table,
      position: 0,
      name: "country",
      type: "number",
      role: "dimension",
      value_labels_json: JSON.stringify(labels),
      profile_json: profileOf([1, 2, 2, 3]),
    });
    const data = dataTablesFromRows(
      [
        { id: "a", file_id: "fa", document_id: "fa", name: "Study 7", row_count: 4, codebook: "Codes" },
        { id: "b", file_id: "fb", document_id: "fb", name: "Study 8", row_count: 4 },
      ],
      [column("ca", "a", { "1": "Region North", "2": "Region South", "3": "Region East" }), column("cb", "b", {})],
      memorySource({}),
    )!;

    const { text } = findDataColumns(data, { query: "country" });

    expect(text.split("\n")[0]).toBe(
      "Columns of 2 tables, each under its own heading. A code's label holds only in its own table: never read one table's codes with another's labels.",
    );
    expect(text).toContain("no codebook: codes are unlabelled, and other tables' labels do not apply");
    expect(text).toContain("values: 1, 2, 3 (no labels)");
    // One table's columns need no such warning.
    expect(findDataColumns(data, { query: "country", tableId: "b" }).text).not.toContain("Columns of");
  });

  it("finds a column by a word inside its name", () => {
    const data = tables(1, [{ id: "c", name: "MRK_QCountry", role: "dimension", values: [1] }]);

    expect(findDataColumns(data, { query: "country" }).text).toContain("MRK_QCountry");
  });
});

describe("review cases", () => {
  it("lets an empty document scope reach no table", async () => {
    await expect(queryDataTable(survey(), { table: "t1", measure: "count" }, [])).rejects.toThrow(DataQueryError);
    expect(findDataColumns(survey(), { query: "region", documentIds: [] }).tables).toEqual([]);
  });

  it("never weights the weight column by itself, and says so", async () => {
    const result = await queryDataTable(survey(true), { table: "t1", measure: "mean", columns: ["weight"] });

    expect(result.rows[0]!.result).toBeCloseTo(10 / 8);
    expect(result.notes.join(" ")).toContain("not weighted by itself");
  });

  it("gives no weighted mean for rows without weight", async () => {
    const data = tables(4, [
      { id: "g", name: "group", role: "dimension", values: [1, 1, 2, 2] },
      { id: "x", name: "x", role: "measure", values: [5, 7, 9, 11] },
      { id: "w", name: "weight", role: "weight", values: [1, 1, null, null] },
    ]);

    const result = await queryDataTable(data, { table: "t1", measure: "mean", columns: ["x"], groupBy: ["group"] });

    expect(result.rows.map((row) => row.result)).toEqual([6, null]);
    expect(result.notes.join(" ")).toContain("have no weight");
  });

  it("refuses a label that matches no single code, listing the codes", async () => {
    const data = tables(3, [
      { id: "s", name: "satisfaction", role: "dimension", values: [1, 2, 3], labels: { "1": "Very dissatisfied", "2": "Neutral", "3": "Very satisfied" } },
    ]);

    await expect(queryDataTable(data, { table: "t1", measure: "share", columns: ["satisfaction"], values: ["very"] })).rejects.toThrow(
      /no single code for "very" \(it matches 2 labels\).*1 = Very dissatisfied/,
    );
    await expect(queryDataTable(data, { table: "t1", measure: "share", columns: ["satisfaction"], values: ["Top 2 box"] })).rejects.toThrow(DataQueryError);
  });

  it("takes a spelling ingestion merged for the value it was merged into, and shows the merge", async () => {
    const data = tables(4, [{ id: "c", name: "country", role: "dimension", values: ["DE", "DE", "France", "DE"], spellings: { DE: ["Germany"] } }]);

    const germany = await queryDataTable(data, { table: "t1", measure: "count", filters: [{ column: "country", op: "in", values: ["Germany"] }] });
    expect(germany.rows[0]!.result).toBe(3);
    expect(findDataColumns(data, { query: "country" }).text).toContain("merged spellings: Germany counted as DE");
  });

  it("matches text without regard to case, and says when a value is in no row", async () => {
    const data = tables(3, [{ id: "c", name: "country", role: "dimension", values: ["Germany", "France", "Germany"] }]);

    const germany = await queryDataTable(data, { table: "t1", measure: "count", filters: [{ column: "country", op: "in", values: ["germany"] }] });
    expect(germany.rows[0]!.result).toBe(2);

    const spain = await queryDataTable(data, { table: "t1", measure: "count", filters: [{ column: "country", op: "in", values: ["Spain"] }] });
    expect(spain.rows[0]!.result).toBe(0);
    expect(spain.notes.join(" ")).toContain("country: no row has spain");
    expect(spain.notes.join(" ")).toContain("No row passes the filters");
  });

  it("refuses to group by an identifier, and groups a quantity by ranges", async () => {
    const minutes = Array.from({ length: 30 }, (_, row) => row + 1);
    const data = tables(30, [
      { id: "i", name: "visit_id", role: "identifier", values: minutes.map((row) => `V${row}`) },
      { id: "m", name: "minutes", role: "measure", values: minutes },
    ]);

    await expect(queryDataTable(data, { table: "t1", measure: "count", groupBy: ["visit_id"] })).rejects.toThrow(/too many to group by/);
    const ranges = await queryDataTable(data, { table: "t1", measure: "count", groupBy: ["minutes"], bins: 3 });
    expect(ranges.rows.map((row) => [row.group.minutes, row.result])).toEqual([
      ["1 to under 10.67", 10],
      ["10.67 to under 20.33", 10],
      ["20.33 to 30", 10],
    ]);
  });

  it("groups dates by period and filters them by ISO bounds", async () => {
    const data = dataTablesFromRows(
      [{ id: "t1", file_id: "f1", document_id: "f1", name: "Visits", row_count: 4 }],
      [
        { id: "d", table_id: "t1", position: 0, name: "visited", type: "date", role: "dimension", profile_json: profileOf(["2024-01-05", "2024-02-11", "2024-02-28", "2024-04-02"]) },
        { id: "a", table_id: "t1", position: 1, name: "amount", type: "number", role: "measure", profile_json: profileOf([10, 20, 30, 40]) },
      ],
      memorySource({ d: ["2024-01-05", "2024-02-11", "2024-02-28", "2024-04-02"], a: [10, 20, 30, 40] }),
    )!;

    const monthly = await queryDataTable(data, { table: "t1", measure: "sum", columns: ["amount"], groupBy: ["visited"] });
    expect(monthly.rows.map((row) => [row.group.visited, row.result])).toEqual([
      ["2024-01", 10],
      ["2024-02", 50],
      ["2024-04", 40],
    ]);
    const quarterly = await queryDataTable(data, { table: "t1", measure: "count", groupBy: ["visited"], period: "quarter" });
    expect(quarterly.rows.map((row) => row.group.visited)).toEqual(["2024-Q1", "2024-Q2"]);
    const february = await queryDataTable(data, { table: "t1", measure: "count", filters: [{ column: "visited", op: "between", min: "2024-02", max: "2024-02" }] });
    expect(february.rows[0]!.result).toBe(2);
    const latest = await queryDataTable(data, { table: "t1", measure: "max", columns: ["visited"] });
    expect(latest.rows[0]!.result).toBe("2024-04-02");
  });

  it("reads numbers written as text, and keeps a leading zero's code", async () => {
    const data = tables(3, [
      { id: "z", name: "postcode", role: "dimension", values: ["007", "7", "007"] },
      { id: "n", name: "score", role: "measure", values: ["7", "9", "x"] },
    ]);

    const scored = await queryDataTable(data, { table: "t1", measure: "count", filters: [{ column: "score", op: "between", min: 8 }] });
    expect(scored.rows[0]!.result).toBe(1);
    const codes = await queryDataTable(data, { table: "t1", measure: "distribution", columns: ["postcode"] });
    expect(codes.rows.map((row) => [row.value, row.count])).toEqual([
      ["007", 2],
      ["7", 1],
    ]);
  });

  it("shows a weighted share with its weighted count", async () => {
    const result = await queryDataTable(survey(true), { table: "t1", measure: "share", columns: ["Q5_alpha"] });

    expect(renderDataResult(result)).toContain("40% (weighted 4 of 10; 4 of n = 8 rows)");
  });

  it("gives a ticked option's distribution over every row, blanks as not ticked", async () => {
    const result = await queryDataTable(survey(), { table: "t1", measure: "distribution", columns: ["Q5_alpha"] });

    expect(result.rows.map((row) => [row.value, row.result])).toEqual([
      ["Product Alpha (1)", 0.5],
      ["(no value)", 0.5],
    ]);
  });

  it("refuses a query that would read too many values", async () => {
    const data = dataTablesFromRows(
      [{ id: "t1", file_id: "f1", document_id: "f1", name: "Huge", row_count: 1_000_000 }],
      Array.from({ length: 30 }, (_, index) => ({ id: `c${index}`, table_id: "t1", position: index, name: `x${index}`, type: "number", role: "measure", profile_json: "{}" })),
      memorySource({}),
    )!;

    await expect(
      queryDataTable(data, { table: "t1", measure: "mean", columns: Array.from({ length: 30 }, (_, index) => `x${index}`) }),
    ).rejects.toThrow(/ask for fewer columns/);
  });

  it("reads a column once when two questions need it at once", async () => {
    const read: string[][] = [];
    const data = survey(false, read);

    await Promise.all([
      queryDataTable(data, { table: "t1", measure: "sum", columns: ["visits"] }),
      queryDataTable(data, { table: "t1", measure: "mean", columns: ["visits"] }),
    ]);

    expect(read).toEqual([["c2"]]);
  });

  it("reports stored values it cannot find instead of reading them as blanks", async () => {
    const data = dataTablesFromRows(
      [{ id: "t1", file_id: "f1", document_id: "f1", name: "Answers", row_count: 3 }],
      [{ id: "c", table_id: "t1", position: 0, name: "visits", type: "number", role: "measure", profile_json: profileOf([1, 2, 3]) }],
      memorySource({}),
    )!;

    await expect(queryDataTable(data, { table: "t1", measure: "sum", columns: ["visits"] })).rejects.toThrow(DataValuesMissingError);
  });
});

// Some cases run SQL in a DuckDB sandbox process, slow to start under a full parallel run.
describe("verification cases", { timeout: 30_000 }, () => {
  it("answers a query whose columns outgrow the cache", async () => {
    const rows = 1_500_000;
    const ids = ["a", "b", "c"];
    const values = Object.fromEntries(ids.map((id) => [id, Array.from({ length: rows }, (_, row) => row % 10)]));
    const data = dataTablesFromRows(
      [{ id: "t1", file_id: "f1", document_id: "f1", name: "Big", row_count: rows }],
      ids.map((id, position) => ({ id, table_id: "t1", position, name: id, type: "number", role: "measure", profile_json: '{"answered": 1}' })),
      memorySource(values),
    )!;

    const result = await queryDataTable(data, { table: "t1", measure: "mean", columns: ids });

    expect(result.rows.map((row) => row.result)).toEqual([4.5, 4.5, 4.5]);
  });

  it("reads number bounds given as text on a number column", async () => {
    const result = await queryDataTable(survey(), { table: "t1", measure: "count", filters: [{ column: "visits", op: "between", min: "20", max: "40" }] });

    expect(result.rows[0]!.result).toBe(3);
  });

  it("takes a code the codebook leaves out, and letter codes in either case", async () => {
    const data = tables(4, [
      { id: "s", name: "sat", role: "dimension", values: [1, 2, 9, 9], labels: { "1": "Low", "2": "High" } },
      { id: "g", name: "grade", role: "dimension", values: ["A", "B", "A", "A"], labels: { A: "Top", B: "Second" } },
    ]);

    const unknown = await queryDataTable(data, { table: "t1", measure: "share", columns: ["sat"], values: [9] });
    expect(unknown.rows[0]).toMatchObject({ count: 2, n: 4 });
    const lower = await queryDataTable(data, { table: "t1", measure: "share", columns: ["grade"], values: ["a"] });
    expect(lower.rows[0]).toMatchObject({ count: 3, value: "Top (A)" });
  });

  it("keeps codes with and without a leading zero apart when grouping", async () => {
    const data = tables(3, [{ id: "z", name: "postcode", role: "dimension", values: ["01000", "1000", "01000"] }]);

    const result = await queryDataTable(data, { table: "t1", measure: "count", groupBy: ["postcode"] });

    expect(result.rows.map((row) => [row.group.postcode, row.result]).sort()).toEqual([
      ["01000", 2],
      ["1000", 1],
    ]);
  });

  it("leaves rows of no weight out of a weighted minimum", async () => {
    const data = tables(3, [
      { id: "x", name: "x", role: "measure", values: [30, 40, 50] },
      { id: "w", name: "weight", role: "weight", values: [0, 0, 1] },
    ]);

    const result = await queryDataTable(data, { table: "t1", measure: "min", columns: ["x"] });

    expect(result.rows[0]).toMatchObject({ result: 50, n: 1 });
  });
});

describe("semantic model", () => {
  function modelled(): DataTables {
    return dataTablesFromRows(
      [
        {
          id: "t1",
          file_id: "f1",
          document_id: "f1",
          name: "Visits",
          row_count: 8,
          description: "Clinic visits in March, one row per visit.",
          grain: "visit",
          time_column: "visited",
          key_columns_json: '["visit_id"]',
          measures_json: JSON.stringify([
            { name: "North visits", description: "Visits in the north.", measure: "count", columns: [], filters: [{ column: "region", op: "in", values: ["North"] }] },
            { name: "Alpha share", description: "Share recommending Alpha.", measure: "share", columns: ["Q5_alpha"] },
            { name: "broken", description: "Not a measure.", measure: "guess", columns: [] },
          ]),
          model_source: "model",
        },
      ],
      [
        { id: "c0", table_id: "t1", position: 0, name: "region", type: "number", role: "dimension", value_labels_json: '{"1":"North","2":"South","3":"East"}', profile_json: profileOf(REGION) },
        { id: "c1", table_id: "t1", position: 1, name: "Q5_alpha", type: "number", role: "flag", profile_json: profileOf(TICKED) },
        { id: "c2", table_id: "t1", position: 2, name: "mins", type: "number", role: "measure", description: "Minutes the visit took", unit: "min", profile_json: profileOf(VISITS) },
      ],
      memorySource({ c0: REGION, c1: TICKED, c2: VISITS }),
    )!;
  }

  it("describes a table by its model and lists its named measures", () => {
    const { text } = findDataColumns(modelled(), { query: "minutes visit took" });

    expect(text).toContain(
      'Model of the table (inferred from its columns - check against the values): "Clinic visits in March, one row per visit."; one row per visit; time column visited; key visit_id.',
    );
    expect(text).toContain('Measures proposed from its columns (pass as use; check what each counts): "North visits" - Visits in the north.');
    expect(text).not.toContain("broken");
    expect(text).toContain("mins [measure, min] | (inferred) Minutes the visit took");
  });

  it("runs a named measure with the query's own groups and filters", async () => {
    const north = await queryDataTable(modelled(), { table: "t1", use: "north visits" });
    expect(north.rows[0]!.result).toBe(3);

    const share = await queryDataTable(modelled(), { table: "t1", use: "Alpha share", groupBy: ["region"] });
    expect(share.rows.map((row) => [row.group.region, row.count])).toEqual([
      ["North (1)", 1],
      ["South (2)", 2],
      ["East (3)", 0],
    ]);

    await expect(queryDataTable(modelled(), { table: "t1", use: "nothing" })).rejects.toThrow(/names no measure "nothing". It names "North visits", "Alpha share"/);
    await expect(queryDataTable(modelled(), { table: "t1", use: "North visits", measure: "mean", columns: ["mins"] })).rejects.toThrow(/is a count/);
    // A flag's share moved to a coded column has no values to count.
    await expect(queryDataTable(modelled(), { table: "t1", use: "Alpha share", columns: ["region"] })).rejects.toThrow(/needs the values/);
    // The query's own filter on a column replaces the measure's.
    const south = await queryDataTable(modelled(), { table: "t1", use: "North visits", filters: [{ column: "region", op: "in", values: ["South"] }] });
    expect(south.rows[0]!.result).toBe(3);
    expect(south.definition).toContain('measure "North visits" (proposed from the columns), as count of rows');
  });
});

describe("graph documents", () => {
  it("names a table's document by the id the graph gives it", async () => {
    const { graphDataTables } = await import("./data-tables");
    const { attachDataTableRows } = await import("../graph-retrieval");
    const dataset = { documents: [{ id: "document_ab12", file_id: "file_1" }], nodes: [] } as never;
    attachDataTableRows(dataset, {
      tables: [{ id: "t1", file_id: "file_1", document_id: "file_1", name: "Answers", row_count: 1 }],
      columns: [{ id: "c", table_id: "t1", position: 0, name: "x", type: "number", role: "measure", profile_json: "{}" }],
      values: memorySource({}),
    });

    const data = graphDataTables(dataset)!;

    expect(data.tables[0]!.documentId).toBe("document_ab12");
    expect(findDataColumns(data, { documentIds: ["document_ab12"] }).tables).toHaveLength(1);
  });
});

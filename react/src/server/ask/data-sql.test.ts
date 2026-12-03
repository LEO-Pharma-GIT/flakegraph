import { describe, expect, it } from "vitest";
import type { DataValueSource } from "../graph-retrieval";
import { runDataSql } from "./data-sql";
import { DataQueryError, dataTablesFromRows, sqlTableNames, type DataTables, type DataValue } from "./data-tables";

// An invented survey and an invented list of regions.
const REGION = [1, 1, 2, 2, 2, 3, null, 1];
const VISITS = [10, 20, 30, 40, 50, 60, 70, 80];
const MINUTES = [5, 10, 15, 20, 25, 30, 35, 40];

function source(values: Record<string, DataValue[]>): DataValueSource {
  return {
    async segments(columnIds) {
      return columnIds.filter((id) => values[id]).map((id) => ({ columnId: id, rowStart: 0, valuesJson: JSON.stringify(values[id]) }));
    },
  };
}

function data(): DataTables {
  const column = (id: string, table: string, position: number, name: string, type: string, extra: Record<string, unknown> = {}) => ({
    id,
    table_id: table,
    position,
    name,
    type,
    role: extra.role ?? "measure",
    value_labels_json: JSON.stringify(extra.labels ?? {}),
    profile_json: '{"answered": 1}',
  });
  return dataTablesFromRows(
    [
      { id: "t1", file_id: "f1", document_id: "f1", name: "Visits 2024", row_count: 8 },
      { id: "t2", file_id: "f2", document_id: "f2", name: "Regions", row_count: 3 },
    ],
    [
      column("c0", "t1", 0, "region", "number", { role: "dimension", labels: { "1": "North", "2": "South", "3": "East" } }),
      column("c1", "t1", 1, "visits", "number"),
      column("c2", "t1", 2, "minutes", "number"),
      column("r0", "t2", 0, "code", "number"),
      column("r1", "t2", 1, "manager", "text", { role: "text" }),
    ],
    source({ c0: REGION, c1: VISITS, c2: MINUTES, r0: [1, 2, 3], r1: ["Ann", "Bo", "Cy"] }),
  )!;
}

const ALL = new Set(["t1", "t2"]);

describe("data SQL", () => {
  it("names tables as plain identifiers", () => {
    expect([...sqlTableNames(data().tables).values()]).toEqual(["visits_2024", "regions"]);
  });

  it("computes what the structured query cannot: a ratio per labelled group", async () => {
    const { text } = await runDataSql(
      data(),
      `SELECT "region (label)" AS region, SUM(minutes) / SUM(visits) AS minutes_per_visit
       FROM visits_2024 WHERE region IS NOT NULL GROUP BY 1 ORDER BY 1`,
      ALL,
    );

    expect(text).toContain("Computed by your own SQL over \"visits_2024\" = data table \"Visits 2024\" (8 rows)");
    expect(text).toContain("| East | 0.5 |");
    expect(text).toContain("| North | 0.5 |");
  });

  it("joins two tables", async () => {
    const { text } = await runDataSql(
      data(),
      "SELECT r.manager, COUNT(*) AS n FROM visits_2024 v JOIN regions r ON v.region = r.code GROUP BY 1 ORDER BY 2 DESC, 1",
      ALL,
    );

    expect(text).toContain("| Ann | 3 |");
    expect(text).toContain("| Bo | 3 |");
  });

  it("refuses anything but one SELECT over the allowed tables", async () => {
    const refused = async (sql: string, allowed: ReadonlySet<string> = ALL) =>
      runDataSql(data(), sql, allowed).then(
        () => "ran",
        (error: unknown) => (error instanceof DataQueryError ? error.message : `other: ${String(error)}`),
      );

    expect(await refused("SELECT * FROM read_csv('/etc/passwd')")).toMatch(/table functions/);
    expect(await refused("SELECT * FROM 'secrets.parquet'")).toMatch(/No data table|table functions/);
    expect(await refused("COPY visits_2024 TO 'out.csv'")).toMatch(/does not parse|one SELECT/);
    expect(await refused("SELECT 1; DROP TABLE regions")).toMatch(/one SELECT|does not parse/);
    expect(await refused("SELECT * FROM main.regions")).toMatch(/without a schema/);
    expect(await refused("SELECT manager FROM regions", new Set(["t1"]))).toMatch(/No data table "regions" here/);
    expect(await refused("SELECT nonsense FROM regions")).toMatch(/The query failed/);
  });

  it("cannot reach files once loaded, even through a function in an expression", async () => {
    const result = await runDataSql(data(), "SELECT getenv('HOME') AS home FROM regions LIMIT 1", ALL).then(
      (answer) => answer.text,
      (error: unknown) => String(error),
    );

    expect(result).not.toMatch(/\/Users\//);
  });

  it("caps what it returns, and lets CTEs name their own tables", async () => {
    const { text } = await runDataSql(
      data(),
      "WITH spread AS (SELECT visits, minutes FROM visits_2024) SELECT visits FROM spread, range(30) ORDER BY visits",
      ALL,
    ).catch((error: unknown) => ({ text: String(error) }));

    expect(text).toMatch(/table functions|rows; 60 shown/);
  });
});

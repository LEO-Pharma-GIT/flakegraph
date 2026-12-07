import { execFileSync } from "node:child_process";
import { describe, expect, it } from "vitest";
import type { DataValueSource } from "../graph-retrieval";
import { runDataSql } from "./data-sql";
import { DataQueryError, dataTablesFromRows, sqlTableNames, type DataTables, type DataValue } from "./data-tables";

// An invented survey and an invented list of regions.
const REGION: DataValue[] = [1, 1, 2, 2, 2, 3, null, 1];
const VISITS = [10, 20, 30, 40, 50, 60, 70, 80];
const MINUTES = [5, 10, 15, 20, 25, 30, 35, 40];

function source(values: Record<string, DataValue[]>): DataValueSource {
  return {
    async segments(columnIds) {
      return columnIds.filter((id) => values[id]).map((id) => ({ columnId: id, rowStart: 0, valuesJson: JSON.stringify(values[id]) }));
    },
  };
}

function data(extraColumns: ReturnType<typeof columnRow>[] = [], extraValues: Record<string, DataValue[]> = {}): DataTables {
  const column = columnRow;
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
      ...extraColumns,
    ],
    source({ c0: REGION, c1: VISITS, c2: MINUTES, r0: [1, 2, 3], r1: ["Ann", "Bo", "Cy"], ...extraValues }),
  )!;
}

function columnRow(id: string, table: string, position: number, name: string, type: string, extra: Record<string, unknown> = {}) {
  return {
    id,
    table_id: table,
    position,
    name,
    type,
    role: extra.role ?? "measure",
    value_labels_json: JSON.stringify(extra.labels ?? {}),
    profile_json: '{"answered": 1}',
  };
}

const ALL = new Set(["t1", "t2"]);

const outcome = (promise: Promise<{ text: string }>) =>
  promise.then(
    (answer) => answer.text,
    (error: unknown) => (error instanceof DataQueryError ? `refused: ${error.message}` : `other: ${String(error)}`),
  );

// Each case starts a DuckDB sandbox process, which under a full parallel run
// can take longer than the default five seconds to come up.
describe("data SQL", { timeout: 30_000 }, () => {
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
    expect(await refused("SELECT * FROM 'secrets.parquet'")).toMatch(/SQL name/);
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

  it("ends a query that builds more than it may hold, and the console goes on", async () => {
    const started = Date.now();
    const result = await outcome(runDataSql(data(), "SELECT len(range(100000000)) AS n FROM regions", ALL));

    expect(result).toMatch(/refused: The query needs more memory/);
    expect(Date.now() - started).toBeLessThan(15_000);
    // The next query runs as ever.
    expect(await outcome(runDataSql(data(), "SELECT COUNT(*) AS n FROM regions", ALL))).toContain("| 3 |");
  }, 30_000);

  it("reads no file named as a table, wherever a CTE of that name is defined", async () => {
    const result = await outcome(
      runDataSql(
        data(),
        `SELECT * FROM (WITH "/etc/hosts" AS (SELECT 1 AS x) SELECT x FROM "/etc/hosts") a, "/etc/hosts" b, regions`,
        ALL,
      ),
    );

    expect(result).toMatch(/refused: Name a data table by its SQL name/);
  });

  it("loads columns whose names SQL cannot tell apart, and joins on USING", async () => {
    const result = await outcome(
      runDataSql(
        data(
          [
            columnRow("c3", "t1", 3, "VISITS", "number"),
            columnRow("c4", "t1", 4, "row_index", "number"),
            columnRow("c5", "t1", 5, "region (label)", "text", { role: "text" }),
          ],
          { c3: [1, 1, 1, 1, 1, 1, 1, 1], c4: [0, 1, 2, 3, 4, 5, 6, 7], c5: ["n", "n", "s", "s", "s", "e", null, "n"] },
        ),
        `SELECT "region (label)", SUM(visits) AS v, SUM(visits_2) AS w, MAX(row_index) AS r, MAX(r.manager) AS m
         FROM visits_2024 JOIN (SELECT code AS region, manager FROM regions) r USING (region) GROUP BY 1 ORDER BY 1`,
        ALL,
      ),
    );

    expect(result).toContain('Column "VISITS" of Visits 2024 is loaded as "VISITS_2"');
    // The column called "region (label)" keeps its name; the labels are not loaded over it.
    expect(result).toContain("| n | 110 | 3 | 7 | Ann |");
  });

  it("reads values as queryDataTable reads them: blanks and odd texts are no numbers, dates are dates", async () => {
    const result = await outcome(
      runDataSql(
        data(
          [
            columnRow("c6", "t1", 6, "score", "number", { labels: { "1": "Low", "2": "High" } }),
            columnRow("c7", "t1", 7, "day", "date", { role: "dimension" }),
          ],
          {
            c6: ["", " ", "0x10", "Infinity", "1,5", "1.0", 2, null],
            c7: ["2024-01-05", "2024-01-31T10:00:00", "2024-02-01", null, null, null, null, null],
          },
        ),
        `SELECT COUNT(score) AS numbers, MAX("score (label)") AS label, COUNT(*) FILTER (WHERE day >= DATE '2024-01-05' AND day < DATE '2024-02-01') AS january, MIN(year(day)) AS y
         FROM visits_2024`,
        ALL,
      ),
    );

    expect(result).toContain("| 2 | Low | 2 | 2024 |");
  });

  it("survives a trailing comment, keeps small numbers and escapes headers", async () => {
    const result = await outcome(runDataSql(data(), "SELECT CAST(1e-7 AS DOUBLE) AS \"p|value\", manager FROM regions ORDER BY 2 LIMIT 1 -- the first;;", ALL));

    expect(result).toContain("| p\\|value | manager |");
    expect(result).toContain("| 1e-7 | Ann |");
  });

  it("reads a table named as a value as all its columns, and shows no row index", async () => {
    const result = await outcome(runDataSql(data(), "SELECT r FROM regions r ORDER BY r.code LIMIT 1", ALL));

    expect(result).toMatch(/code.*1.*manager.*Ann/);
    expect(await outcome(runDataSql(data(), "SELECT * FROM regions LIMIT 1", ALL))).not.toMatch(/row_index/);
  });

  it("gives the sandbox none of the console's environment", async () => {
    const result = await outcome(runDataSql(data(), "SELECT current_setting('secret_directory') AS s FROM regions LIMIT 1", ALL));

    expect(result).not.toContain(process.env.HOME ?? "/Users/");
  });

  it("settles a query whose sandbox dies while it loads, and frees its place", async () => {
    // The second table's values take a while to read; meanwhile the sandbox is killed.
    const slow: DataValueSource = {
      async segments(columnIds) {
        if (columnIds.includes("r0") || columnIds.includes("r1")) {
          const children = execFileSync("pgrep", ["-P", String(process.pid), "-f", "data-sql-worker"]).toString().trim().split("\n");
          for (const pid of children) if (pid) process.kill(Number(pid), "SIGKILL");
          await new Promise((resolve) => setTimeout(resolve, 300));
        }
        return source({ c0: REGION, c1: VISITS, r0: [1, 2, 3], r1: ["Ann", "Bo", "Cy"] }).segments(columnIds);
      },
    };
    // Built afresh for each query, so its values are read - and the sandbox killed - each time.
    const tables = () => dataTablesFromRows(
      [
        { id: "t1", file_id: "f1", document_id: "f1", name: "Visits 2024", row_count: 8 },
        { id: "t2", file_id: "f2", document_id: "f2", name: "Regions", row_count: 3 },
      ],
      [columnRow("c1", "t1", 0, "visits", "number"), columnRow("r0", "t2", 0, "code", "number")],
      slow,
    )!;

    const started = Date.now();
    for (let attempt = 0; attempt < 3; attempt += 1) {
      const result = await outcome(runDataSql(tables(), "SELECT SUM(visits) AS v, COUNT(code) AS c FROM visits_2024, regions", ALL));
      expect(result).toMatch(/refused: The query sandbox stopped/);
    }
    expect(Date.now() - started).toBeLessThan(10_000);
    // Every place is free again.
    expect(await outcome(runDataSql(data(), "SELECT COUNT(*) AS n FROM regions", ALL))).toContain("| 3 |");
  }, 30_000);

  it("runs a query in a sandbox started ahead of it, used once and then ended", async () => {
    const sandboxes = () => {
      try {
        return execFileSync("pgrep", ["-P", String(process.pid), "-f", "data-sql-worker"]).toString().trim().split("\n").filter(Boolean);
      } catch {
        return [];
      }
    };
    expect(await outcome(runDataSql(data(), "SELECT COUNT(*) AS n FROM regions", ALL))).toContain("| 3 |");
    const [waiting] = sandboxes();
    expect(sandboxes()).toHaveLength(1);

    expect(await outcome(runDataSql(data(), "SELECT COUNT(*) AS n FROM visits_2024", ALL))).toContain("| n |");
    // The waiting sandbox ran that query and was ended; another waits for the next.
    await new Promise((resolve) => setTimeout(resolve, 100));
    expect(sandboxes()).toHaveLength(1);
    expect(sandboxes()).not.toContain(waiting);
  });

  it("shows at most forty columns of a result", async () => {
    const wide = Array.from({ length: 100 }, (_, index) => `visits AS v${index}`).join(", ");
    const result = await outcome(runDataSql(data(), `SELECT ${wide} FROM visits_2024 LIMIT 1`, ALL));

    expect(result).toContain("The result has 100 columns; the first 40 are shown.");
    expect(result).toContain("| v39 |");
    expect(result.split("\n").find((line) => line.startsWith("| v0"))).not.toContain("v40");
  });

  it("stops a question's query when the question is stopped", async () => {
    const controller = new AbortController();
    const running = outcome(
      runDataSql(data(), "WITH RECURSIVE r(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM r) SELECT max(n) FROM r, regions", ALL, controller.signal),
    );
    setTimeout(() => controller.abort(), 500);
    const started = Date.now();

    expect(await running).toMatch(/The question was stopped/);
    expect(Date.now() - started).toBeLessThan(5_000);
  }, 30_000);
});

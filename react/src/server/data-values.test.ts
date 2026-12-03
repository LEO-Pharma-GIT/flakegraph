import { tmpdir } from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { parquetDataValues, ranges } from "./data-values";

// 41 invented segments of 40 columns in row groups of 16, as the Python writer
// stores them; column c07 is stored in two segments.
const FIXTURE = path.join(__dirname, "__fixtures__", "data-values", "data_values.parquet");

describe("data values in Parquet", () => {
  it("reads the segments of the columns asked for, from whichever row groups hold them", async () => {
    const segments = await parquetDataValues(FIXTURE).segments(["c01", "c07", "c39"]);

    const byColumn = segments
      .map((segment) => [segment.columnId, segment.rowStart, JSON.parse(segment.valuesJson)])
      .sort((a, b) => String(a[0]).localeCompare(String(b[0])) || Number(a[1]) - Number(b[1]));
    expect(byColumn).toEqual([
      ["c01", 0, [1, null, 10]],
      ["c07", 0, [7, null]],
      ["c07", 2, ["seven"]],
      ["c39", 0, [39, null, 390]],
    ]);
  });

  it("finds nothing for an unknown column or a graph without the file", async () => {
    expect(await parquetDataValues(FIXTURE).segments(["missing"])).toEqual([]);
    expect(await parquetDataValues(path.join(tmpdir(), "no-such-graph", "data_values.parquet")).segments(["c01"])).toEqual([]);
  });
});

describe("row ranges", () => {
  it("joins consecutive rows into runs", () => {
    expect(ranges([0, 1, 2, 5, 7, 8])).toEqual([
      [0, 3],
      [5, 6],
      [7, 9],
    ]);
    expect(ranges([])).toEqual([]);
  });
});

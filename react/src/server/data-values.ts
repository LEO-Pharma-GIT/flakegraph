import { stat } from "node:fs/promises";
import type { DataValueSegment, DataValueSource } from "./graph-retrieval";

/**
 * The values of a graph's data columns as a local graph stores them: a
 * `data_values.parquet` file with one row per segment of one column's values,
 * written in small row groups.
 *
 * The file's `column_id` column - a few bytes a row - is read once to find
 * where each column's segments are; a question then reads only the rows of
 * the columns it uses, so a graph's values are never decoded all at once.
 */
export function parquetDataValues(file: string): DataValueSource {
  let located: { stamp: string; rows: Promise<Map<string, number[]>> } | null = null;

  return {
    async segments(columnIds) {
      const found = await stat(file).catch(() => null);
      if (!found || columnIds.length === 0) return [];
      const { asyncBufferFromFile, parquetMetadataAsync, parquetReadObjects } = await import("hyparquet");
      const buffer = await asyncBufferFromFile(file);
      const metadata = await parquetMetadataAsync(buffer);
      // A file written again since the last question is located again.
      const stamp = `${found.mtimeMs}:${found.size}`;
      if (located?.stamp !== stamp) {
        located = {
          stamp,
          rows: parquetReadObjects({ file: buffer, metadata, columns: ["column_id"] }).then((rows) => {
            const byColumn = new Map<string, number[]>();
            rows.forEach((row, index) => {
              const id = String(row.column_id ?? "");
              const list = byColumn.get(id) ?? [];
              list.push(index);
              byColumn.set(id, list);
            });
            return byColumn;
          }),
        };
      }
      const current = located;
      // A failed read is not kept: the next question locates the columns again.
      const byColumn = await current.rows.catch((error: unknown) => {
        if (located === current) located = null;
        throw error;
      });
      const wanted = [...new Set(columnIds)].flatMap((id) => byColumn.get(id) ?? []).sort((a, b) => a - b);
      const segments: DataValueSegment[] = [];
      for (const [start, end] of ranges(wanted)) {
        const rows = await parquetReadObjects({
          file: buffer,
          metadata,
          columns: ["column_id", "row_start", "values_json"],
          rowStart: start,
          rowEnd: end,
        });
        for (const row of rows) {
          segments.push({
            columnId: String(row.column_id ?? ""),
            rowStart: Number(row.row_start ?? 0),
            valuesJson: String(row.values_json ?? "[]"),
          });
        }
      }
      return segments;
    },
  };
}

/** Sorted row numbers as half-open runs of consecutive rows. */
export function ranges(rows: readonly number[]): [number, number][] {
  const runs: [number, number][] = [];
  for (const row of rows) {
    const last = runs.at(-1);
    if (last && row === last[1]) last[1] = row + 1;
    else if (!last || row > last[1]) runs.push([row, row + 1]);
  }
  return runs;
}

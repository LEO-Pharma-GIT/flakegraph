import { mkdtemp, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { scanPii } from "./pii";

describe("scanPii", () => {
  it("reads the opening of each text file, keeping the listing's order", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "fg-pii-"));
    const object = async (name: string, text: string) => {
      const file = path.join(root, name);
      await writeFile(file, text);
      return { name, uri: file, sizeBytes: text.length, modifiedAt: null };
    };
    const objects = [
      await object("first.txt", "Contact jane.doe@example.com for access."),
      await object("late.txt", `${"é".repeat(3999)} 123-45-6789`),
      await object("wide.md", `${"€".repeat(3980)} 987-65-4321`),
      { name: "remote.txt", uri: "s3://bucket/remote.txt", sizeBytes: 1, modifiedAt: null },
      await object("binary.pdf", "123-45-6789"),
    ];
    const hits = await scanPii(objects as never);
    expect(hits.map((hit) => [path.basename(hit.source), hit.kind, hit.snippet])).toEqual([
      ["first.txt", "email", "jane.doe@example.com"],
      ["wide.md", "ssn", "987-65-4321"],
    ]);
  });
});

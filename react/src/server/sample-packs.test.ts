import { mkdir, mkdtemp } from "node:fs/promises";
import { tmpdir } from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { availableSamplePacks } from "./sample-packs";

describe("availableSamplePacks", () => {
  it("answers from one read for a minute, then sees a pack downloaded since", async () => {
    const root = await mkdtemp(path.join(tmpdir(), "sample-packs-"));
    const start = 1_000_000;
    expect(await availableSamplePacks(root, start)).toEqual([]);

    await mkdir(path.join(root, "data/martial_arts/files"), { recursive: true });
    const first = availableSamplePacks(root, start + 1_000);
    expect(first).toBe(availableSamplePacks(root, start + 2_000));
    expect(await first).toEqual([]);

    const later = await availableSamplePacks(root, start + 61_000);
    expect(later.map((pack) => pack.path)).toEqual(["data/martial_arts/files"]);
  });
});

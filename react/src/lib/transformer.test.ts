import path from "node:path";
import superjson from "superjson";
import { describe, expect, it } from "vitest";
import { graphForBrowser, loadLocalGraph } from "@/server/graph";
import { isPlainJson, markPlain, transformer } from "./transformer";

/** What the browser ends up with: the answer encoded, sent as JSON text, parsed and decoded. */
const overTheWire = (value: unknown) =>
  transformer.output.deserialize(JSON.parse(JSON.stringify(transformer.output.serialize(value))));

describe("tRPC transformer", () => {
  it("sends a marked plain answer as a superjson envelope without meta", () => {
    const answer = markPlain({ nodes: [{ id: "n1", weight: 0.5, tags: ["a"], extra: null }], ok: true });
    expect(transformer.output.serialize(answer)).toEqual({ json: answer });
    expect(overTheWire(answer)).toEqual(answer);
    // Any superjson reader decodes it the same way.
    expect(superjson.deserialize(JSON.parse(JSON.stringify(transformer.output.serialize(answer))))).toEqual(answer);
  });

  it("falls back to superjson for a marked answer JSON would change", () => {
    const when = new Date("2026-01-02T03:04:05.000Z");
    for (const answer of [{ when }, { score: Number.NaN }, { gone: undefined }, { list: [1, undefined] }, { zero: -0 }, { big: BigInt(10) }]) {
      const marked = markPlain({ ...answer });
      expect(transformer.output.serialize(marked)).toEqual(superjson.serialize(marked));
      expect(overTheWire(marked)).toEqual(superjson.deserialize(JSON.parse(JSON.stringify(superjson.serialize(marked)))));
    }
    expect((overTheWire(markPlain({ when })) as { when: Date }).when).toBeInstanceOf(Date);
  });

  it("leaves unmarked answers to superjson", () => {
    const answer = { name: "plain" };
    expect(transformer.output.serialize(answer)).toEqual(superjson.serialize(answer));
    const dated = { at: new Date(0) };
    expect(overTheWire(dated)).toEqual(dated);
  });

  it("tells plain JSON from values superjson would annotate", () => {
    expect(isPlainJson({ a: [1, "x", null, { b: true }] })).toBe(true);
    expect(isPlainJson(Object.create(null))).toBe(true);
    expect(isPlainJson([1, , 3])).toBe(false);
    expect(isPlainJson(new Map())).toBe(false);
    expect(isPlainJson({ a: Number.POSITIVE_INFINITY })).toBe(false);
  });

  it("sends a local graph plain", async () => {
    const graph = graphForBrowser(await loadLocalGraph(path.join(__dirname, "../server/__fixtures__/graph")));
    expect(graph.nodes.length).toBeGreaterThan(0);
    expect(transformer.output.serialize(graph)).toEqual({ json: graph });
    expect(overTheWire(graph)).toEqual(superjson.deserialize(JSON.parse(JSON.stringify(superjson.serialize(graph)))));
  });
});

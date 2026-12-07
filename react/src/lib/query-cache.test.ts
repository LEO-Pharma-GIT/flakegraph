import { QueryClient } from "@tanstack/react-query";
import { describe, expect, it, vi } from "vitest";
import {
  mergeQueryChanges,
  prepareQueryFamily,
  prepareQueryUpdate,
  updateQueryCache,
  updateQueryFamily,
} from "./query-cache";

type Item = { id: string; label: string };
type View = { mode: string; nested: { a: number; b: number }; items: Item[] };

const view = (): View => ({ mode: "off", nested: { a: 1, b: 2 }, items: [{ id: "x", label: "X" }] });

describe("mergeQueryChanges", () => {
  it("merges objects field by field and replaces arrays whole", () => {
    expect(mergeQueryChanges(view(), { nested: { b: 3 }, items: [] })).toEqual({ mode: "off", nested: { a: 1, b: 3 }, items: [] });
  });

  it("applies list changes in order: remove, update, upsert, add", () => {
    const merged = mergeQueryChanges(view(), undefined, {
      items: {
        remove: [{ id: "x" }],
        upsert: [{ id: "y", label: "Y" }],
        add: [{ id: "z", label: "Z" }],
      },
    });
    expect(merged?.items).toEqual([
      { id: "y", label: "Y" },
      { id: "z", label: "Z" },
    ]);
    expect(mergeQueryChanges(view(), undefined, { items: { upsert: [{ id: "x", label: "X2" }] } })?.items).toEqual([
      { id: "x", label: "X2" },
    ]);
    expect(mergeQueryChanges(view(), undefined, { items: { update: [{ id: "x", label: "X3" }] } })?.items).toEqual([
      { id: "x", label: "X3" },
    ]);
  });

  it("refuses a change that does not fit the cached list, so the query is read again", () => {
    expect(mergeQueryChanges(view(), undefined, { items: { update: [{ id: "missing", label: "?" }] } })).toBeUndefined();
    expect(mergeQueryChanges(view(), undefined, { items: { add: [{ id: "x", label: "again" }] } })).toBeUndefined();
  });
});

describe("updateQueryCache", () => {
  const key = ["thing"];

  it("applies a mutation's answer when nothing wrote the query since it was sent", async () => {
    const client = new QueryClient();
    client.setQueryData(key, view());
    const revision = prepareQueryUpdate(client, key);
    const applied = await updateQueryCache<View>(client, key, (current) => ({ ...current, mode: "on" }), { revision });
    expect(applied).toBe(true);
    expect(client.getQueryData<View>(key)?.mode).toBe("on");
  });

  it("reads the query again instead when another write crossed the mutation", async () => {
    const client = new QueryClient();
    client.setQueryData(key, view());
    const revision = prepareQueryUpdate(client, key);
    client.setQueryData(key, { ...view(), mode: "auto-fill" });
    const invalidate = vi.spyOn(client, "invalidateQueries");
    const applied = await updateQueryCache<View>(client, key, (current) => ({ ...current, mode: "on" }), { revision });
    expect(applied).toBe(false);
    expect(client.getQueryData<View>(key)?.mode).toBe("auto-fill");
    expect(invalidate).toHaveBeenCalledWith({ queryKey: key, exact: true });
  });

  it("reads the query again when the change does not fit", async () => {
    const client = new QueryClient();
    client.setQueryData(key, view());
    const revision = prepareQueryUpdate(client, key);
    const invalidate = vi.spyOn(client, "invalidateQueries");
    const applied = await updateQueryCache<View>(client, key, () => undefined, { revision });
    expect(applied).toBe(false);
    expect(invalidate).toHaveBeenCalled();
  });

  it("captures no revision for a query without settled data", () => {
    const client = new QueryClient();
    expect(prepareQueryUpdate(client, key)).toBeUndefined();
  });
});

describe("query families", () => {
  it("captures only the members a change touches and updates each against its own revision", async () => {
    const client = new QueryClient();
    client.setQueryData(["run", "a"], { graphId: "g1", name: "old" });
    client.setQueryData(["run", "b"], { graphId: "g2", name: "other" });
    const family = prepareQueryFamily<{ graphId: string; name: string }>(client, ["run"], (run) => run.graphId === "g1");
    expect(family.map((member) => member.key)).toEqual([["run", "a"]]);
    await updateQueryFamily<{ graphId: string; name: string }>(client, family, (run) => ({ ...run, name: "new" }));
    expect(client.getQueryData(["run", "a"])).toEqual({ graphId: "g1", name: "new" });
    expect(client.getQueryData(["run", "b"])).toEqual({ graphId: "g2", name: "other" });
  });
});

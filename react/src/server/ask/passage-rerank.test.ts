import { afterEach, describe, expect, it, vi } from "vitest";
import { resetBreakers } from "./breaker";
import { resetPassageReranker, resolvePassageReranker } from "./passage-rerank";
import { resetProviderEnv } from "./provider-env";

const ENV = ["FLAKEGRAPH_ASK_RERANK_MODEL", "FLAKEGRAPH_ASK_RERANK_BASE_URL", "FLAKEGRAPH_ASK_RERANK_API_KEY", "FLAKEGRAPH_ASK_BASE_URL", "FLAKEGRAPH_ASK_API_KEY"];

function configure(values: Record<string, string>) {
  for (const name of ENV) delete process.env[name];
  Object.assign(process.env, values);
  resetProviderEnv();
  resetPassageReranker();
  resetBreakers();
}

afterEach(() => {
  configure({});
  vi.unstubAllGlobals();
});

function stubRerank(score: (text: string) => number) {
  const calls: { url: string; body: { model: string; query: string; documents: string[] }; auth: string | null }[] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url: string, init: RequestInit) => {
      const body = JSON.parse(String(init.body));
      calls.push({ url, body, auth: new Headers(init.headers).get("authorization") });
      const results = body.documents.map((text: string, index: number) => ({ index, relevance_score: score(text) })).reverse();
      return new Response(JSON.stringify({ results }), { status: 200 });
    }),
  );
  return calls;
}

describe("passage reranker", () => {
  it("is off unless a model is named", () => {
    configure({ FLAKEGRAPH_ASK_BASE_URL: "http://gateway/v1" });
    expect(resolvePassageReranker()).toBeNull();
  });

  it("orders passages by the service's scores at <base>/rerank, with the Ask key on the Ask host", async () => {
    configure({ FLAKEGRAPH_ASK_RERANK_MODEL: "ranker", FLAKEGRAPH_ASK_BASE_URL: "http://gateway/v1/", FLAKEGRAPH_ASK_API_KEY: "sk-ask" });
    const calls = stubRerank((text) => (text.includes("kelp") ? 0.9 : text.includes("quay") ? 0.5 : 0.1));
    const order = await resolvePassageReranker()!.rerank("otters", ["the quay", "nothing", "otters in kelp"]);
    expect(order?.map((item) => item.position)).toEqual([2, 0, 1]);
    expect(order?.[0]?.score).toBe(0.9);
    expect(calls[0]).toMatchObject({ url: "http://gateway/v1/rerank", auth: "Bearer sk-ask", body: { model: "ranker", query: "otters" } });
  });

  it("never sends the Ask key to a rerank host of its own", async () => {
    configure({ FLAKEGRAPH_ASK_RERANK_MODEL: "ranker", FLAKEGRAPH_ASK_RERANK_BASE_URL: "http://ranker", FLAKEGRAPH_ASK_BASE_URL: "http://gateway/v1", FLAKEGRAPH_ASK_API_KEY: "sk-ask" });
    const calls = stubRerank(() => 1);
    await resolvePassageReranker()!.rerank("q", ["a", "b"]);
    expect(calls[0]!.auth).toBeNull();
  });

  it("scores a passage once per query", async () => {
    configure({ FLAKEGRAPH_ASK_RERANK_MODEL: "ranker", FLAKEGRAPH_ASK_BASE_URL: "http://gateway/v1" });
    const calls = stubRerank((text) => text.length);
    const reranker = resolvePassageReranker()!;
    await reranker.rerank("q", ["aa", "b"]);
    expect((await reranker.rerank("q", ["b", "aa", "ccc"]))?.map((item) => item.position)).toEqual([2, 1, 0]);
    expect(calls[1]!.body.documents).toEqual(["ccc"]);
  });

  it("returns null when the service fails, and does not call it again for a while", async () => {
    configure({ FLAKEGRAPH_ASK_RERANK_MODEL: "ranker", FLAKEGRAPH_ASK_BASE_URL: "http://gateway/v1" });
    const down = vi.fn(async () => new Response("down", { status: 503 }));
    vi.stubGlobal("fetch", down);
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const reranker = resolvePassageReranker()!;
    expect(await reranker.rerank("q", ["a", "b"])).toBeNull();
    expect(await reranker.rerank("q2", ["c", "d"])).toBeNull();
    expect(down).toHaveBeenCalledTimes(1);
  });
});

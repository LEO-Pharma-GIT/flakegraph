import "server-only";

import { createHash } from "node:crypto";
import { breakerFor } from "./breaker";
import { errorMessage } from "./errors";
import { ASK_BASE_VARIABLES, ASK_KEY_VARIABLES, askEnv, first } from "./provider-env";

/**
 * A cross-encoder that reorders a search's candidate passages by how well
 * each answers the query.
 *
 * Fusing words and meaning finds the passages that bear on a question; which
 * of them a reading is given is decided by their order, and a cross-encoder,
 * reading query and passage together, orders them better than either ranking
 * does. It needs no change to what ingestion stores, so it works for any graph
 * and at any collection size: it only ever sees one search's candidates.
 *
 * `FLAKEGRAPH_ASK_RERANK_MODEL` names the model and turns it on; it is called
 * at `<base>/rerank` with a Cohere-shaped body, as LiteLLM, vLLM and most
 * rerank services accept. The base and key are the Ask model's unless
 * `FLAKEGRAPH_ASK_RERANK_BASE_URL` and `FLAKEGRAPH_ASK_RERANK_API_KEY` name
 * others; a rerank endpoint of its own never receives the Ask model's key. Any
 * failure keeps the fused order.
 */

export interface RankedPassage {
  position: number;
  score: number;
}

export interface PassageReranker {
  modelId: string;
  /**
   * Each candidate's position in `texts` with its relevance score (0 to 1 for
   * the usual cross-encoders), best first; null when the call fails or the
   * service failed moments ago.
   */
  rerank(query: string, texts: readonly string[], abortSignal?: AbortSignal): Promise<RankedPassage[] | null>;
}

const RERANK_TIMEOUT_MS = 10 * 60_000;
/** A passage is judged on its opening: the cross-encoder's context is the query and this. */
const RERANK_PASSAGE_CHARS = 2_000;
const SCORES_KEPT = 20_000;
/**
 * Passages sent in one request. A reading searches every document with the
 * same queries, and the service scores each pair on its own, so one query's
 * passages from every document go together: vLLM and TEI batch a request's
 * pairs on the GPU, and Cohere's own API takes at most 1,000.
 */
const RERANK_BATCH_PASSAGES = 500;
/** Requests to the service at once, from every question this process answers. */
const RERANK_CONCURRENCY = 4;
/** How long a query's passages gather before they are sent: a reading's searches start within this of each other. */
const RERANK_GATHER_MS = 2;

let cached: PassageReranker | null | undefined;

export function resetPassageReranker(): void {
  cached = undefined;
}

export function resolvePassageReranker(): PassageReranker | null {
  if (cached === undefined) {
    cached = loadReranker();
  }
  return cached;
}

function loadReranker(): PassageReranker | null {
  const env = askEnv();
  const modelId = first(env, ["FLAKEGRAPH_ASK_RERANK_MODEL"]);
  if (!modelId) {
    return null;
  }
  const askBase = first(env, ASK_BASE_VARIABLES);
  const ownBase = first(env, ["FLAKEGRAPH_ASK_RERANK_BASE_URL"]);
  const base = (ownBase ?? askBase)?.replace(/\/+$/, "");
  if (!base) {
    return null;
  }
  const sharesAskHost = !ownBase || (askBase !== undefined && ownBase.replace(/\/+$/, "") === askBase.replace(/\/+$/, ""));
  const key = first(env, ["FLAKEGRAPH_ASK_RERANK_API_KEY"]) ?? (sharesAskHost ? first(env, ASK_KEY_VARIABLES) : undefined);
  return cohereShapedReranker(modelId, `${base}/rerank`, key);
}

/** A passage's score is kept by a digest of its query and text, not by the text itself. */
function passageKey(query: string, text: string): string {
  return createHash("sha256").update(query).update("\u0000").update(text).digest("base64");
}

/** One request's passages for one query, and who waits on them. */
interface Batch {
  query: string;
  texts: string[];
  keys: string[];
  /** Settles once the request has ended, scored or not. */
  done: Promise<void>;
  settle: () => void;
  /** A caller without a signal of its own waits on it: the request is never abandoned. */
  unbounded: boolean;
  /** Callers still waiting; the request is abandoned once none is. */
  waiting: number;
  stop: AbortController;
  forget: (() => void)[];
}

/**
 * Scores are kept per query and passage: a question's readings search each
 * document with the same parts of the question, and a passage scored once
 * keeps its score. Passages wanted for one query at about the same time - a
 * reading's searches of each of its documents - are scored in one request,
 * and a passage already being scored is waited for rather than sent again.
 */
function cohereShapedReranker(modelId: string, url: string, key: string | undefined): PassageReranker {
  const scores = new Map<string, number>();
  const remember = (id: string, score: number) => {
    if (scores.size >= SCORES_KEPT) {
      scores.delete(scores.keys().next().value!);
    }
    scores.set(id, score);
  };
  const breaker = () => breakerFor(`passage reranking with ${modelId}`);
  const slot = limiter(RERANK_CONCURRENCY);
  const gathering = new Map<string, Batch>();
  const scoring = new Map<string, Batch>();
  const send = async (batch: Batch) => {
    // Sent once: when full, or when its gathering time is up.
    if (gathering.get(batch.query) !== batch) return;
    gathering.delete(batch.query);
    const release = await slot();
    try {
      // A service that just failed is not waited on again: every search would wait out the timeout.
      if ((!batch.unbounded && batch.waiting === 0) || !breaker().allows()) return;
      const timeout = AbortSignal.timeout(RERANK_TIMEOUT_MS);
      try {
        const response = await fetch(url, {
          method: "POST",
          headers: { "content-type": "application/json", ...(key ? { authorization: `Bearer ${key}` } : {}) },
          body: JSON.stringify({ model: modelId, query: batch.query, documents: batch.texts, top_n: batch.texts.length }),
          signal: batch.unbounded ? timeout : AbortSignal.any([batch.stop.signal, timeout]),
        });
        if (!response.ok) {
          throw new Error(`${response.status} ${(await response.text()).slice(0, 300)}`);
        }
        const body = (await response.json()) as { results?: { index?: number; relevance_score?: number }[] };
        for (const result of body.results ?? []) {
          const id = typeof result.index === "number" ? batch.keys[result.index] : undefined;
          if (id !== undefined && typeof result.relevance_score === "number") {
            remember(id, result.relevance_score);
          }
        }
        breaker().succeeded();
      } catch (error) {
        // Abandoned by every question that wanted it: not the service's failure.
        if (!batch.stop.signal.aborted) breaker().failed(`${errorMessage(error)}; keeping the fused order`);
      }
    } finally {
      release();
      for (const id of batch.keys) if (scoring.get(id) === batch) scoring.delete(id);
      for (const forget of batch.forget) forget();
      batch.settle();
    }
  };
  const batchFor = (query: string): Batch => {
    const open = gathering.get(query);
    if (open) return open;
    let settle!: () => void;
    const done = new Promise<void>((resolve) => (settle = resolve));
    const batch: Batch = { query, texts: [], keys: [], done, settle, unbounded: false, waiting: 0, stop: new AbortController(), forget: [] };
    gathering.set(query, batch);
    setTimeout(() => void send(batch), RERANK_GATHER_MS);
    return batch;
  };
  const join = (batch: Batch, signal: AbortSignal | undefined) => {
    if (!signal) {
      batch.unbounded = true;
      return;
    }
    batch.waiting += 1;
    const leave = () => {
      batch.waiting -= 1;
      if (batch.waiting === 0 && !batch.unbounded) batch.stop.abort();
    };
    signal.addEventListener("abort", leave, { once: true });
    batch.forget.push(() => signal.removeEventListener("abort", leave));
  };
  return {
    modelId,
    async rerank(query, texts, abortSignal) {
      abortSignal?.throwIfAborted();
      const clipped = texts.map((text) => text.slice(0, RERANK_PASSAGE_CHARS));
      const ids = clipped.map((text) => passageKey(query, text));
      const joined = new Set<Batch>();
      for (const [index, id] of ids.entries()) {
        if (scores.has(id)) continue;
        let batch = scoring.get(id);
        if (!batch) {
          if (!breaker().allows()) return null;
          batch = batchFor(query);
          batch.texts.push(clipped[index]!);
          batch.keys.push(id);
          scoring.set(id, batch);
          if (batch.texts.length >= RERANK_BATCH_PASSAGES) void send(batch);
        }
        if (!joined.has(batch)) {
          joined.add(batch);
          join(batch, abortSignal);
        }
      }
      if (joined.size) {
        await untilAborted(Promise.all([...joined].map((batch) => batch.done)), abortSignal);
      }
      if (ids.some((id) => !scores.has(id))) {
        return null;
      }
      // Ties keep the fused order.
      return ids
        .map((id, position) => ({ position, score: scores.get(id)! }))
        .sort((left, right) => right.score - left.score || left.position - right.position);
    },
  };
}

/** At most `width` holders at once; each acquisition resolves to its release. */
function limiter(width: number): () => Promise<() => void> {
  let active = 0;
  const queue: (() => void)[] = [];
  const release = () => {
    const next = queue.shift();
    if (next) next();
    else active -= 1;
  };
  return async () => {
    if (active < width) active += 1;
    else await new Promise<void>((resolve) => queue.push(resolve));
    return release;
  };
}

/** Wait for `work`, or throw the signal's reason as soon as it aborts. */
async function untilAborted(work: Promise<unknown>, signal: AbortSignal | undefined): Promise<void> {
  if (!signal) {
    await work;
    return;
  }
  let stop!: () => void;
  const stopped = new Promise<never>((_, reject) => {
    stop = () => reject(signal.reason);
    signal.addEventListener("abort", stop, { once: true });
  });
  try {
    await Promise.race([work, stopped]);
  } finally {
    signal.removeEventListener("abort", stop);
  }
}

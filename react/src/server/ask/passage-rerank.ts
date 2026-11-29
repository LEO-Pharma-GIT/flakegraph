import "server-only";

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

/**
 * Scores are kept per query and passage: a question's readings search each
 * document with the same parts of the question, and a passage scored once
 * keeps its score.
 */
function cohereShapedReranker(modelId: string, url: string, key: string | undefined): PassageReranker {
  const scores = new Map<string, number>();
  const remember = (id: string, score: number) => {
    if (scores.size >= SCORES_KEPT) {
      scores.delete(scores.keys().next().value!);
    }
    scores.set(id, score);
  };
  return {
    modelId,
    async rerank(query, texts, abortSignal) {
      const clipped = texts.map((text) => text.slice(0, RERANK_PASSAGE_CHARS));
      const ids = clipped.map((text) => `${query}\u0000${text}`);
      const unscored = [...new Set(clipped.filter((_, index) => !scores.has(ids[index]!)))];
      if (unscored.length) {
        // A service that just failed is not waited on again: every search would wait out the timeout.
        const breaker = breakerFor(`passage reranking with ${modelId}`);
        if (!breaker.allows()) {
          return null;
        }
        const signal = abortSignal ? AbortSignal.any([abortSignal, AbortSignal.timeout(RERANK_TIMEOUT_MS)]) : AbortSignal.timeout(RERANK_TIMEOUT_MS);
        try {
          const response = await fetch(url, {
            method: "POST",
            headers: { "content-type": "application/json", ...(key ? { authorization: `Bearer ${key}` } : {}) },
            body: JSON.stringify({ model: modelId, query, documents: unscored, top_n: unscored.length }),
            signal,
          });
          if (!response.ok) {
            throw new Error(`${response.status} ${(await response.text()).slice(0, 300)}`);
          }
          const body = (await response.json()) as { results?: { index?: number; relevance_score?: number }[] };
          for (const result of body.results ?? []) {
            const text = typeof result.index === "number" ? unscored[result.index] : undefined;
            if (text !== undefined && typeof result.relevance_score === "number") {
              remember(`${query}\u0000${text}`, result.relevance_score);
            }
          }
          breaker.succeeded();
        } catch (error) {
          abortSignal?.throwIfAborted();
          breaker.failed(`${errorMessage(error)}; keeping the fused order`);
          return null;
        }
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

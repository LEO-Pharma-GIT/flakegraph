/** Reciprocal Rank Fusion smoothing constant (Cormack et al. 2009). */
export const RRF_K = 60;

export const RELATION_BLEND_DISTANCE_WEIGHT = 0.6;
export const RELATION_BLEND_TOPOLOGY_WEIGHT = 0.4;

export const COMMUNITY_BLEND_DISTANCE_WEIGHT = 0.7;
export const COMMUNITY_BLEND_RATING_WEIGHT = 0.3;

export const GLOBAL_ENTITY_BLEND_ENTITY_WEIGHT = 0.7;
export const GLOBAL_ENTITY_BLEND_COMMUNITY_WEIGHT = 0.3;

export const GLOBAL_MAX_RELATIONS = 20;
export const GLOBAL_CONTRIBUTING_ENTITY_OVERSAMPLE_FACTOR = 3;

/** Hub community ratings are 0-10; missing ratings use a neutral 0.5 penalty. */
export const COMMUNITY_RATING_MAX = 10;

export const RERANK_COMMUNITY_SHORTLIST_OVERSAMPLE_FACTOR = 3;
export const RERANK_COMMUNITY_SHORTLIST_FLOOR_BONUS = 6;
export const CHUNK_RERANK_OVERFETCH_FACTOR = 3;
export const ENTITY_RERANK_OVERFETCH_FACTOR = 3;
export const RERANK_SCORE_MIN = 0;
export const RERANK_SCORE_MAX = 10;
export const RERANK_CHUNK_PROMPT_CHAR_LIMIT = 1_500;
export const RERANK_COMMUNITY_PROMPT_CHAR_LIMIT = 1_500;
export const RERANK_ENTITY_PROMPT_CHAR_LIMIT = 800;
export const RERANK_LLM_CALL_TIMEOUT_MS = 10 * 60_000;
// The gateway keeps a request running after its caller gives up, and a model
// that never closes its JSON writes until the context window is full: about an
// hour holding one of an engine's slots. So every helper call has a ceiling
// well above what it needs, and a time limit of its own.
export const RERANK_MAX_OUTPUT_TOKENS = 32;
export const PLANNER_MAX_OUTPUT_TOKENS = 512;
export const DRIFT_MAX_OUTPUT_TOKENS = 1_024;
export const HELPER_LLM_CALL_TIMEOUT_MS = 10 * 60_000;
export const LLM_RERANK_CONCURRENCY = 4;

export const GRAPH_SEARCH_CONTEXT_CHAR_BUDGET = 40_000;
// The findings of documents read one by one are a question's main evidence,
// and are fitted to this by giving each document a fair share (renderFindings)
// rather than cut off after the first documents.
export const FINDINGS_CHAR_BUDGET = 150_000;
export const TOOL_COMMUNITY_FINDINGS_SLICE = 5;
export const TOOL_ENTITY_RESULTS_SLICE = 15;
export const TOOL_RELATION_RESULTS_SLICE = 20;
export const TOOL_ENTITY_DESCRIPTION_CHAR_LIMIT = 400;
export const TOOL_RELATION_SEGMENT_CHAR_LIMIT = 200;
export const TOOL_DEFAULT_TOP_K = 20;
export const TOOL_MAX_TOP_K = 40;
export const TOOL_DOCUMENT_QUOTE_DEFAULT = 8;
export const TOOL_DOCUMENT_QUOTE_MAX = 20;
export const TOOL_NEIGHBORHOOD_ENTITY_MAX = 40;
export const TOOL_NEIGHBORHOOD_RELATION_MAX = 60;

export const ENTITY_SOURCE_CHUNK_CHAR_LIMIT = 2_000;
export const ENTITY_SOURCE_CHUNK_MAX = 50;
export const EDGE_EVIDENCE_CHAR_LIMIT = 1_000;
export const EDGE_EVIDENCE_CHUNK_MAX = 10;

export const GRAPH_LOCAL_ENTITY_TOP_K_MIN = 5;
export const GRAPH_LOCAL_ENTITY_TOP_K_RATIO = 0.75;
export const GRAPH_LOCAL_RELATION_TOP_K_FLOOR = 10;
export const GRAPH_LOCAL_ENTITY_EVIDENCE_MULTIPLIER = 4;
export const LOCAL_BACKDROP_COMMUNITY_CAP = 4;

export const GLOBAL_GROUNDING_TOP_K_MIN = 3;
export const GLOBAL_GROUNDING_TOP_K_MAX = 6;

export const DRIFT_PRIMER_COMMUNITIES = 4;
export const DRIFT_FOLLOWUP_COUNT = 3;
export const DRIFT_FOLLOWUP_QUESTION_CHAR_MAX = 240;
export const DRIFT_PRIMER_SUMMARY_CHAR_LIMIT = 1_500;
export const DRIFT_CHUNK_CHAR_BUDGET = 40_000;
export const DRIFT_MAX_RELATIONS = 24;
export const DRIFT_FOLLOWUP_PRUNE_DISTANCE = 0.75;

export const ACCESSIBLE_RELATIONS_LIMIT = 200;
export const AGENT_MAX_STEPS = 12;
// Roughly 80,000 tokens, leaving a long way to the 131,072-token context window.
export const ASK_EVIDENCE_CHAR_BUDGET = 200_000;
export const ASK_ANSWER_MAX_OUTPUT_TOKENS = 8_192;
// When the model stops searching and answers from what it has. Well inside the
// stream's limit, because on a busy engine the answer itself takes minutes.
export const ASK_ANSWER_BY_MS = 30 * 60_000;
// How long one question may take, tool calls and reasoning included. Generous,
// because a question that reads its documents one by one waits for shared
// reading slots while others are read, a reasoning model on a busy engine takes
// minutes, and a question cut short has no answer at all.
export const ASK_STREAM_TIMEOUT_MS = 90 * 60_000;
// The longest an NDJSON answer stays silent: while the model reads and writes,
// a status repeats at this interval, so no client or proxy between the console
// and its caller takes a long answer for a dead connection.
export const ASK_HEARTBEAT_MS = 15_000;
/**
 * How long a question waits for its graph before the reply opens. A graph that
 * cannot be read is refused with a status of its own within this time; one
 * still being read after it, the first time since a restart, is waited for
 * inside the stream, because callers give up on a reply that has not begun.
 */
export const ASK_OPEN_AFTER_MS = 10_000;

// The shortest search term kept, unless it holds a digit: one letter on its
// own is an initial, a list marker or what an apostrophe leaves behind
// ("company's"), while two letters are often a code that matters ("EU", "UK").
export const MIN_TOKEN_LENGTH = 2;
// Plural folding leaves short words alone ("bus", "gas").
export const MIN_PLURAL_LENGTH = 4;
// What a matched term adds to a keyword score beyond its count: the old
// scorer's bonus for a whole-word match, which every match now is.
export const MATCHED_TERM_BONUS = 2;

// Okapi BM25 term-frequency saturation and length normalisation, at the
// values the literature and most search engines settle on (Robertson et al.).
export const BM25_K1 = 1.2;
export const BM25_B = 0.75;

// Passage search: how many passages a call returns by default, how deep each
// ranking is read before fusion (enough that a passage one method ranks 80th
// can still surface when the other ranks it highly), and how much of a
// neighbouring chunk an expanded passage carries on each side. At about 800
// characters a chunk, the default stays well inside one tool's text budget
// even when every passage is expanded.
export const PASSAGE_DEFAULT_TOP_K = 12;
export const PASSAGE_FUSION_DEPTH = 100;
// With a reranker, a search fuses this many times the passages it returns,
// within these bounds, and the reranker picks among them.
export const PASSAGE_RERANK_FACTOR = 3;
export const PASSAGE_RERANK_MIN = 16;
export const PASSAGE_RERANK_MAX = 40;
export const PASSAGE_NEIGHBOUR_CHAR_LIMIT = 400;
export const PASSAGE_CHAR_LIMIT = 4_000;

// The query embedding is one short request, but it queues behind whatever else
// the embedding server is doing, bulk embedding included; searching by words
// alone costs the search its meaning, so it waits rather than gives up.
export const ASK_EMBEDDING_TIMEOUT_MS = 5 * 60_000;

export const DEFAULT_AZURE_API_VERSION = "2024-12-01-preview";
export const DEFAULT_AZURE_DEPLOYMENT = "gpt-4.1-mini-2025-04-14";
export const DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1";
export const DEFAULT_OLLAMA_MODEL = "qwen3:4b-instruct";

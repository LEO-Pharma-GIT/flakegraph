import "server-only";

import { readFile } from "node:fs/promises";
import { createAnthropic } from "@ai-sdk/anthropic";
import { createAzure } from "@ai-sdk/azure";
import { createOpenAI } from "@ai-sdk/openai";
import type { LanguageModelV4, SharedV4ProviderOptions as ProviderOptions } from "@ai-sdk/provider";
import { wrapLanguageModel, type LanguageModel } from "ai";
import {
  DEFAULT_AZURE_API_VERSION,
  DEFAULT_AZURE_DEPLOYMENT,
  DEFAULT_OLLAMA_BASE_URL,
  DEFAULT_OLLAMA_MODEL,
} from "./constants";
import {
  ASK_API_VERSION_VARIABLES,
  ASK_BASE_VARIABLES,
  ASK_KEY_VARIABLES,
  askEnv,
  azureOpenAiBase,
  first,
  isAzureHost,
  OLLAMA_BASE_VARIABLES,
  ollamaOpenAiBase,
  ollamaReachable,
  resetProviderEnv,
} from "./provider-env";

export interface AskModel {
  languageModel: LanguageModel;
  provider: "azure" | "openai" | "ollama" | "snowflake";
  /**
   * The wire the model is called over. Claude on Cortex speaks Anthropic's
   * Messages API, which takes thinking and the output room other models get;
   * everything else is OpenAI-compatible.
   */
  api?: "anthropic" | "openai";
  modelId: string;
  billed: boolean;
  /**
   * Call options for the structured helper calls - planning, scoring, follow-up
   * questions, type suggestions - as opposed to the answer itself.
   *
   * They are classification tasks whose output is a small JSON object, and a
   * reasoning model's free-form thinking multiplies their latency without
   * changing the verdict: the query planner measured 15 s thinking against
   * 2.7 s without, and a search runs dozens of scoring calls. So they ask for
   * no reasoning effort unless `FLAKEGRAPH_ASK_STRUCTURED_REASONING` says
   * otherwise (`inherit` sends nothing and lets the model decide).
   */
  structuredOptions: { providerOptions?: ProviderOptions };
}

/** Room added to a call asked to think, beyond what every call has. */
const REASONING_MAX_OUTPUT_TOKENS = 16_384;

/**
 * The model as it writes the answer, checks it, and chooses the documents it
 * rests on: thinking first when `FLAKEGRAPH_ASK_ANSWER_REASONING` names an
 * effort. Weighing what many documents show is where a model gains from it; the
 * other helper calls do not.
 */
export function answerModel(model: AskModel): LanguageModel {
  const effort = askEnv().FLAKEGRAPH_ASK_ANSWER_REASONING?.trim();
  if (!effort || typeof model.languageModel === "string") {
    return model.languageModel;
  }
  // Asked to think, a model weighing many documents may think past the room
  // every call has for it - 23,600 tokens before one answer - and the answer
  // it then writes is cut off. Cortex's OpenAI-compatible endpoint refuses the
  // larger limit; its Messages API takes it.
  const room = refusesThinkingRoom(model) ? 0 : REASONING_MAX_OUTPUT_TOKENS;
  return wrapLanguageModel({
    model: model.languageModel,
    middleware: {
      transformParams: async ({ params }) => ({
        ...params,
        // A model that thinks takes no temperature.
        temperature: undefined,
        maxOutputTokens: params.maxOutputTokens === undefined ? undefined : params.maxOutputTokens + room,
        providerOptions: { ...params.providerOptions, ...reasoningOptions(model, effort, params.providerOptions) },
      }),
    },
  });
}

/**
 * Whether the model's endpoint refuses a step that must call a tool. Cortex's
 * Messages API rejects tool_choice "any" and "tool" for Claude, and Anthropic's
 * own rejects them whenever the model thinks: such a step offers its one tool
 * and lets the model choose, which it does from the instruction.
 */
export function refusesForcedTool(model: AskModel): boolean {
  return model.api === "anthropic";
}

/** Whether the model's endpoint refuses output beyond its model's own small limit. */
function refusesThinkingRoom(model: AskModel): boolean {
  return model.provider === "snowflake" && model.api !== "anthropic";
}

/**
 * The provider options asking a model to think at an effort: Anthropic's
 * adaptive thinking for Claude on the Messages API, `reasoningEffort` for an
 * OpenAI-compatible model.
 */
function reasoningOptions(
  model: AskModel,
  effort: string,
  current: ProviderOptions | undefined,
): ProviderOptions {
  if (model.api === "anthropic") {
    return { anthropic: { ...current?.anthropic, thinking: { type: "adaptive" }, effort } };
  }
  return { openai: { ...current?.openai, reasoningEffort: effort } };
}

// Some models think before they answer whatever is asked of them, and what they
// think counts against the limit: a call cut off mid-thought returns nothing,
// and its caller falls back to working without it. Every limit below is for
// what a call writes; this is added for what it thinks first, and costs
// nothing to a model that does not use it.
const THINKING_MAX_OUTPUT_TOKENS = 16_384;

/** The model with room to think before whatever a call asks it to write. */
export function withThinkingRoom(model: AskModel | null): AskModel | null {
  // Cortex's OpenAI-compatible endpoint refuses more output than its model
  // allows, as low as 8,192 tokens.
  if (!model || refusesThinkingRoom(model) || typeof model.languageModel === "string") {
    return model;
  }
  const languageModel = wrapLanguageModel({
    model: model.languageModel,
    middleware: {
      transformParams: async ({ params }) =>
        params.maxOutputTokens === undefined ? params : { ...params, maxOutputTokens: params.maxOutputTokens + THINKING_MAX_OUTPUT_TOKENS },
    },
  });
  return { ...model, languageModel };
}

const STRUCTURED_REASONING_EFFORTS = ["none", "minimal", "low", "medium", "high", "inherit"] as const;
type StructuredReasoning = (typeof STRUCTURED_REASONING_EFFORTS)[number];

function structuredOptions(env: Record<string, string | undefined>): AskModel["structuredOptions"] {
  const raw = env.FLAKEGRAPH_ASK_STRUCTURED_REASONING?.trim() || "none";
  const effort = (STRUCTURED_REASONING_EFFORTS as readonly string[]).includes(raw) ? (raw as StructuredReasoning) : null;
  if (effort === null) {
    throw new Error(
      `FLAKEGRAPH_ASK_STRUCTURED_REASONING is "${raw}"; expected one of ${STRUCTURED_REASONING_EFFORTS.join(", ")}.`,
    );
  }
  // Azure serves the same chat model class, so both read the openai options.
  return effort === "inherit" ? {} : { providerOptions: { openai: { reasoningEffort: effort } } };
}

/**
 * The options of a structured call that must not think, whatever effort the
 * others are given: one that keeps whatever it cannot rule out argues itself
 * out of keeping when it reasons first.
 */
export const WITHOUT_REASONING: AskModel["structuredOptions"] = structuredOptions({});

let cached: AskModel | null | undefined;
// Whether the resolved model answered a probe. A local engine is assumed
// from its address alone, and one that is not running would otherwise be
// "configured" and fail every call; the probe settles it once per process.
let probed: Promise<void> | null = null;

export function resetAskModel(): void {
  cached = undefined;
  cachedReader = undefined;
  probed = null;
  resetProviderEnv();
}

export function resolveAskModel(): AskModel | null {
  if (cached !== undefined) {
    return cached;
  }
  cached = withThinkingRoom(loadAskModel());
  return cached;
}

/**
 * Resolve the model and confirm a local engine is actually there.
 *
 * Every request entry point awaits this before the synchronous readers run;
 * a hosted provider is taken at its word, an Ollama address is asked for its
 * model list with a short timeout and dropped when it does not answer. The
 * probe is the one request the console makes on its own: a GET to the
 * loopback address `FLAKEGRAPH_ASK_OLLAMA_BASE_URL` or `OLLAMA_HOST` names
 * (127.0.0.1:11434 by default), once per process, and only when no hosted
 * provider is configured.
 */
export async function probeAskModel(): Promise<AskModel | null> {
  const model = resolveAskModel();
  if (!model || model.provider !== "ollama") {
    return model;
  }
  probed ??= (async () => {
    const base = ollamaBaseUrl();
    try {
      const response = await fetch(`${base}/api/tags`, { signal: AbortSignal.timeout(OLLAMA_PROBE_TIMEOUT_MS) });
      if (!response.ok) {
        cached = null;
      }
    } catch {
      cached = null;
    }
  })();
  await probed;
  return cached ?? null;
}

const OLLAMA_PROBE_TIMEOUT_MS = 1_500;

function ollamaBaseUrl(): string {
  const env = askEnv();
  const base = first(env, OLLAMA_BASE_VARIABLES) ?? DEFAULT_OLLAMA_BASE_URL;
  return base.replace(/\/$/, "").replace(/\/v1$/, "");
}

/** A hosted Azure or OpenAI-compatible model, or null when its key or base URL is missing. */
function hostedModel(
  env: Record<string, string | undefined>,
  config: { key?: string; base?: string; model: string; azureApi?: string; structured: AskModel["structuredOptions"] },
): AskModel | null {
  const { key, base, model, structured } = config;
  if (!key || !base) {
    return null;
  }
  if (isAzureHost(base)) {
    const baseURL = azureOpenAiBase(base);
    const apiVersion = first(env, ASK_API_VERSION_VARIABLES) ?? DEFAULT_AZURE_API_VERSION;
    // Reasoning deployments that refuse function tools on Chat Completions take
    // them on the Responses API, which Azure serves on its v1 surface by model.
    const languageModel =
      config.azureApi === "responses"
        ? createAzure({ baseURL, apiKey: key, apiVersion: "v1" }).responses(model)
        : createAzure({ baseURL, apiKey: key, apiVersion, useDeploymentBasedUrls: true }).chat(model);
    return { languageModel, provider: "azure", modelId: model, billed: true, structuredOptions: structured };
  }
  const openai = createOpenAI({ baseURL: base.replace(/\/$/, ""), apiKey: key });
  return { languageModel: openai.chat(model), provider: "openai", modelId: model, billed: true, structuredOptions: structured };
}

/**
 * A Cortex model, inside Snowflake. Claude goes to Cortex's Messages API, the
 * only endpoint that serves Claude 5.x ("unknown model" on Chat Completions);
 * other models go to Cortex Chat Completions, which is OpenAI-compatible. Both
 * take tools and JSON Schema output, and the service authenticates with its own
 * OAuth token, read afresh for every call since the platform rotates it. Null
 * outside Snowflake (no SNOWFLAKE_HOST) or when no model is named.
 */
export function snowflakeCortexModel(
  env: Record<string, string | undefined>,
  model: string | undefined,
  structured: AskModel["structuredOptions"],
): AskModel | null {
  const host = env.SNOWFLAKE_HOST?.trim();
  if (!model || !host) {
    return null;
  }
  const tokenPath = env.FLAKEGRAPH_SNOWFLAKE_TOKEN_PATH?.trim() || "/snowflake/session/token";
  const settings = {
    baseURL: `https://${host}/api/v2/cortex/v1`,
    // Replaced below by the service's token; the client only needs one to be set.
    apiKey: "snowflake-session",
    fetch: async (input: RequestInfo | URL, init?: RequestInit) => {
      const token = (await readFile(/*turbopackIgnore: true*/ tokenPath, "utf8")).trim();
      const headers = new Headers(init?.headers);
      headers.delete("x-api-key");
      headers.set("Authorization", `Bearer ${token}`);
      headers.set("X-Snowflake-Authorization-Token-Type", "OAUTH");
      return fetch(input, { ...init, headers });
    },
  };
  if (model.startsWith("claude-")) {
    return {
      languageModel: cachingPrompts(createAnthropic(settings)(model)),
      provider: "snowflake",
      api: "anthropic",
      modelId: model,
      billed: true,
      structuredOptions: anthropicStructured(structured),
    };
  }
  return {
    languageModel: createOpenAI(settings).chat(model),
    provider: "snowflake",
    api: "openai",
    modelId: model,
    billed: true,
    structuredOptions: structured,
  };
}

/**
 * Claude on Cortex with every request marked for caching. Cortex then caches
 * each prompt up to its last block, and the next step of the same question,
 * which resends the tools, the instructions and every step so far, reads all
 * of that at the cache-read rate instead of paying for it again.
 */
function cachingPrompts(model: LanguageModelV4): LanguageModelV4 {
  return wrapLanguageModel({
    model,
    middleware: {
      transformParams: async ({ params }) => ({
        ...params,
        providerOptions: {
          ...params.providerOptions,
          anthropic: { ...params.providerOptions?.anthropic, cacheControl: { type: "ephemeral" } },
        },
      }),
    },
  });
}

/**
 * Structured-call options for Claude: no thinking is Claude's default, so
 * "none" sends nothing, and any other effort asks for adaptive thinking at it.
 */
function anthropicStructured(structured: AskModel["structuredOptions"]): AskModel["structuredOptions"] {
  const effort = structured.providerOptions?.openai?.reasoningEffort;
  if (typeof effort !== "string" || effort === "none" || effort === "minimal") {
    return {};
  }
  return { providerOptions: { anthropic: { thinking: { type: "adaptive" }, effort } } };
}

let cachedReader: AskModel | null | undefined;

/**
 * The model that reads each document one by one for a question that spans
 * many. It is the Ask model unless `FLAKEGRAPH_ASK_READER_MODEL` names another,
 * with `FLAKEGRAPH_ASK_READER_BASE_URL`, `FLAKEGRAPH_ASK_READER_API_KEY` and
 * `FLAKEGRAPH_ASK_READER_AZURE_API` (each the Ask model's when unset): a
 * question reads dozens of documents and writes one answer, so the two can be
 * priced and placed apart.
 */
export function resolveReaderModel(): AskModel | null {
  if (cachedReader !== undefined) {
    return cachedReader;
  }
  const env = askEnv();
  const cortexReader = first(env, ["FLAKEGRAPH_ASK_READER_CORTEX_MODEL"]);
  if (cortexReader) {
    cachedReader = withThinkingRoom(snowflakeCortexModel(env, cortexReader, readerStructured(env)));
    return cachedReader;
  }
  const model = first(env, ["FLAKEGRAPH_ASK_READER_MODEL"]);
  cachedReader = model
    ? withThinkingRoom(
        hostedModel(env, {
          key: first(env, ["FLAKEGRAPH_ASK_READER_API_KEY"]) ?? first(env, ASK_KEY_VARIABLES),
          base: first(env, ["FLAKEGRAPH_ASK_READER_BASE_URL"]) ?? first(env, ASK_BASE_VARIABLES),
          model,
          azureApi: first(env, ["FLAKEGRAPH_ASK_READER_AZURE_API"]) ?? first(env, ["FLAKEGRAPH_ASK_AZURE_API"]),
          structured: readerStructured(env),
        }),
      )
    : resolveAskModel();
  return cachedReader;
}

function readerStructured(env: Record<string, string | undefined>): AskModel["structuredOptions"] {
  const raw = env.FLAKEGRAPH_ASK_READER_STRUCTURED_REASONING?.trim();
  return raw ? structuredOptions({ FLAKEGRAPH_ASK_STRUCTURED_REASONING: raw }) : structuredOptions(env);
}

export function askModelConfigured(): boolean {
  return resolveAskModel() != null;
}

function loadAskModel(): AskModel | null {
  const env = askEnv();
  const structured = structuredOptions(env);
  const cortex = snowflakeCortexModel(env, first(env, ["FLAKEGRAPH_ASK_CORTEX_MODEL"]), structured);
  if (cortex) {
    return cortex;
  }
  const hosted = hostedModel(env, {
    key: first(env, ASK_KEY_VARIABLES),
    base: first(env, ASK_BASE_VARIABLES),
    model: first(env, ["FLAKEGRAPH_ASK_MODEL", "AZURE_OPENAI_DEPLOYMENT"]) ?? DEFAULT_AZURE_DEPLOYMENT,
    azureApi: first(env, ["FLAKEGRAPH_ASK_AZURE_API"]),
    structured,
  });
  if (hosted) {
    return hosted;
  }

  const ollamaBase = first(env, OLLAMA_BASE_VARIABLES) ?? DEFAULT_OLLAMA_BASE_URL;
  const ollamaModel = first(env, ["FLAKEGRAPH_ASK_OLLAMA_MODEL"]) ?? DEFAULT_OLLAMA_MODEL;
  if (ollamaReachable(ollamaBase)) {
    const openai = createOpenAI({
      baseURL: ollamaOpenAiBase(ollamaBase),
      apiKey: "ollama",
    });
    return {
      languageModel: openai.chat(ollamaModel),
      provider: "ollama",
      modelId: ollamaModel,
      billed: false,
      structuredOptions: structured,
    };
  }

  return null;
}

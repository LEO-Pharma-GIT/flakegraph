import "server-only";

import {
  createAgentUIStream,
  createUIMessageStream,
  createUIMessageStreamResponse,
  type UIMessage,
} from "ai";
import type { GraphDataset } from "../protocol/schema";
import { ASK_HEARTBEAT_MS, ASK_OPEN_AFTER_MS, ASK_STREAM_TIMEOUT_MS } from "./constants";
import { AskModelMissingError, createAskAgent, type ClassifiedQuestion } from "./agent";
import { AskHttpError, isAbortError } from "./errors";
import { answerFromGrounding, emptyGrounding, groundingFromToolOutput, mergeGrounding } from "./grounding";
import { loadAskDataset, perspectiveScope, resolveAskRun } from "./load";
import { classifyQuestion } from "./question-scope";
import { probeAskModel, resolveAskModel } from "./model";
import { answerCheckEnabled, evidenceFromOutput, readOneByOne } from "./answer-check";
import { checkedAnswer, documentsShown } from "./checked-answer";
import { renderStudies, studyFindingsFromOutput, type StudyFinding } from "./per-document";
import { encodeAskEvent } from "./protocol";
import { acceptFormat, clampTopK, extractQuestion, parseDocumentIds, parseMode, toUiUserMessage } from "./request";
import { lexicalAsk } from "./lexical";
import { mergeAskScope, isScoped } from "./scope";
import { ASK_TOOL_NAMES } from "./tools";
import type {
  AskAnswer,
  AskRequestBody,
  AskScope,
  AskStreamEvent,
  QueryMode,
  SearchProgressUpdate,
} from "./types";
import { PROGRESS_LABELS } from "./types";

export type AskUIMessage = UIMessage<never, { status: SearchProgressUpdate }>;

export async function handleAskRequest(request: Request): Promise<Response> {
  // Ends what was started for an answer that is refused before it streams.
  const refused = new AbortController();
  try {
    const body = (await request.json().catch(() => ({}))) as AskRequestBody;
    const format = acceptFormat(request, body);
    const runId = body.runId?.trim() || new URL(request.url).searchParams.get("runId") || "";
    if (!runId) {
      throw new AskHttpError(400, "runId is required.", "missing_run");
    }
    const question = extractQuestion(body);
    if (question.trim().length < 2) {
      throw new AskHttpError(400, "question must be at least 2 characters.", "missing_question");
    }
    const mode = parseMode(body.mode ?? new URL(request.url).searchParams.get("mode"));
    const topK = clampTopK(body.topK);
    const documentIds = parseDocumentIds(body.documentIds);
    // Who asks and of which run is settled first; the graph is then read
    // while the model is probed, the perspective looked up and the question
    // classified. The answer starts once the graph is in, so a graph that
    // cannot be read is refused with its 409, or after ASK_OPEN_AFTER_MS.
    const run = await resolveAskRun({ headers: request.headers, runId });
    const dataset = loadAskDataset(run);
    dataset.catch(() => undefined);
    const signal = AbortSignal.any([request.signal, refused.signal]);
    // Without a language model the graph still answers with its own text:
    // matching entities, relations and quotes. Both stream shapes carry it.
    const [model, perspective] = await Promise.all([
      probeAskModel(),
      perspectiveScope(body.perspectiveId, run.snapshot.graphId),
    ]);
    // What the question asks for needs only the question: it is decided while the graph is read.
    const classified = model ? { question, scope: classifyQuestion(question, signal) } : undefined;
    classified?.scope.catch(() => undefined);
    const scope = mergeAskScope(perspective, documentIds ? { documentIds } : undefined);
    if (!model) {
      const answer = lexicalAsk(await dataset, question, mode === "global" ? "global" : "local", scope);
      return format === "ndjson"
        ? lexicalNdjsonResponse(answer)
        : lexicalUiResponse(answer);
    }
    await settledWithin(dataset, ASK_OPEN_AFTER_MS);
    const answering = { request, question, mode, topK, dataset, scope, classified, signal, refused };
    return format === "ndjson" ? streamAskNdjson(answering) : streamAskUi({ ...answering, body });
  } catch (error) {
    refused.abort();
    return askErrorResponse(error);
  }
}

/** Waits for the promise, but no longer than this; a failure within the time is thrown. */
async function settledWithin(promise: Promise<unknown>, ms: number): Promise<void> {
  let timer: NodeJS.Timeout | undefined;
  const late = new Promise<void>((resolve) => {
    timer = setTimeout(resolve, ms);
  });
  try {
    await Promise.race([promise, late]);
  } finally {
    clearTimeout(timer);
  }
}

export function askCatalog(origin: string) {
  const model = resolveAskModel();
  return {
    service: "flakegraph-ask",
    origin,
    path: "/api/ask",
    methods: ["GET", "POST"],
    auth: {
      session: "Browser SSO / workspace identity",
      apiKey: ["Authorization: Bearer $FLAKEGRAPH_API_KEY", "x-flakegraph-api-key: $FLAKEGRAPH_API_KEY"],
    },
    formats: {
      ui: "AI SDK UI message stream for useChat / DefaultChatTransport",
      ndjson: "application/x-ndjson events: status, tool, text, citation, then one done or one error (timeout, no_answer, ...)",
    },
    body: {
      runId: "required",
      question: "string, or last user message in messages[]",
      messages: "UIMessage[] from the AI SDK",
      mode: "local | global | hybrid | drift | auto",
      perspectiveId: "optional workspace perspective",
      documentIds: "optional document id subset (same as hub fileIds)",
      format: "ui | ndjson",
      topK: "1-40",
    },
    tools: [...ASK_TOOL_NAMES],
    model: model
      ? { configured: true, provider: model.provider, billed: model.billed }
      : { configured: false, provider: null, billed: false },
  };
}

/** What answering a question takes, once it is known who asks and of which run. */
interface Answering {
  request: Request;
  question: string;
  mode?: QueryMode;
  topK: number;
  /** Read already, or still being read when that takes longer than ASK_OPEN_AFTER_MS. */
  dataset: Promise<GraphDataset>;
  scope?: AskScope;
  classified?: ClassifiedQuestion;
  /** The request's, ended too when the answer fails before its agent starts. */
  signal: AbortSignal;
  refused: AbortController;
}

/** The agent, once the graph is read. */
async function answeringAgent(args: Answering, onProgress: (update: SearchProgressUpdate) => void) {
  let dataset: GraphDataset;
  try {
    dataset = await args.dataset;
  } catch (error) {
    args.refused.abort();
    throw error;
  }
  return createAskAgent({
    dataset,
    scope: args.scope,
    preferredMode: args.mode,
    defaultTopK: args.topK,
    onProgress,
    signal: args.signal,
    classified: args.classified,
  });
}

function streamAskUi(args: Answering & { body: AskRequestBody }) {
  const uiMessages =
    Array.isArray(args.body.messages) && args.body.messages.length > 0
      ? args.body.messages
      : [toUiUserMessage(args.question)];

  const stream = createUIMessageStream({
    execute: async ({ writer }) => {
      writer.write({
        type: "data-status",
        data: {
          phase: "loading_graph",
          message: PROGRESS_LABELS.loading_graph,
          detail: args.mode ? `mode=${args.mode}` : "mode=auto",
        },
        transient: true,
      });
      const agent = await answeringAgent(args, (update) => {
        writer.write({ type: "data-status", data: update, transient: true });
      });
      writer.write({
        type: "data-status",
        data: { phase: "answering", message: PROGRESS_LABELS.answering },
        transient: true,
      });
      const agentStream = await createAgentUIStream({
        agent,
        uiMessages,
        abortSignal: args.request.signal,
        timeout: ASK_STREAM_TIMEOUT_MS,
      });
      // Forwarded chunk by chunk so the documents read one by one can follow
      // the answer, before the message finishes.
      const studies = new Map<string, StudyFinding>();
      // Once documents have been read one by one, the answer written from
      // their findings is held back, checked against them, and sent checked.
      const evidence: string[] = [];
      const shown = new Set<string>();
      let read = false;
      let held = "";
      let answered = false;
      let failed = false;
      let finish: (typeof agentStream extends AsyncIterable<infer CHUNK> ? CHUNK : never) | null = null;
      for await (const chunk of agentStream) {
        if (chunk.type === "finish") {
          finish = chunk;
          continue;
        }
        const holding = read && answerCheckEnabled();
        if (holding && (chunk.type === "text-start" || chunk.type === "text-delta" || chunk.type === "text-end")) {
          if (chunk.type === "text-delta") held += chunk.delta;
          answered ||= chunk.type === "text-delta" && Boolean(chunk.delta);
          continue;
        }
        writer.write(chunk);
        if (chunk.type === "tool-output-available") {
          for (const study of studyFindingsFromOutput(chunk.output)) {
            studies.set(study.documentId, study);
          }
          const found = evidenceFromOutput(chunk.output);
          if (found) evidence.push(found);
          for (const id of documentsShown(chunk.output)) shown.add(id);
          read ||= readOneByOne(chunk.output);
        }
        answered ||= chunk.type === "text-delta" && Boolean(chunk.delta);
        failed ||= chunk.type === "error" || chunk.type === "abort";
      }
      let listed = [...studies.values()];
      if (held.trim()) {
        let text = held;
        if (!failed) {
          writer.write({ type: "data-status", data: { phase: "answering", message: "Checking the answer against the documents" }, transient: true });
          ({ answer: text, studies: listed } = await checkedAnswer({ dataset: await args.dataset, question: args.question, answer: held, evidence, studies: listed, documentIds: shown, scope: args.scope, signal: args.request.signal }));
        }
        writer.write({ type: "text-start", id: "answer" });
        writer.write({ type: "text-delta", id: "answer", delta: text });
        writer.write({ type: "text-end", id: "answer" });
      }
      const appendix = answered && !failed ? renderStudies(listed) : "";
      if (appendix) {
        writer.write({ type: "text-start", id: "studies" });
        writer.write({ type: "text-delta", id: "studies", delta: `\n\n${appendix}` });
        writer.write({ type: "text-end", id: "studies" });
      }
      if (finish) {
        writer.write(finish);
      }
    },
    // A refusal raised once the stream is under way says what it is; anything
    // else keeps the SDK's word, which shows no server detail.
    onError: (error) => (error instanceof AskHttpError ? error.message : "An error occurred."),
  });
  return createUIMessageStreamResponse({ stream });
}

const LEXICAL_NOTE =
  "\n\n_No language model is configured for this console, so this is the graph's own text: the entities, relations and quotes that match, without a written answer._";

/** The lexical answer as the console's message stream: one tool result and one text. */
function lexicalUiResponse(answer: AskAnswer): Response {
  const toolCallId = "lexical";
  const stream = createUIMessageStream({
    execute: ({ writer }) => {
      writer.write({ type: "tool-input-available", toolCallId, toolName: "searchGraph", input: { query: answer.question, mode: answer.mode } });
      writer.write({
        type: "tool-output-available",
        toolCallId,
        output: {
          mode: answer.mode,
          citations: answer.citations,
          entityIds: answer.entityIds,
          relationIds: answer.relationIds,
          communityIds: answer.communityIds,
          counts: { entities: answer.entityIds.length, evidence: answer.citations.length },
        },
      });
      writer.write({ type: "text-start", id: "answer" });
      writer.write({ type: "text-delta", id: "answer", delta: `${answer.summary}${LEXICAL_NOTE}` });
      writer.write({ type: "text-end", id: "answer" });
    },
  });
  return createUIMessageStreamResponse({ stream });
}

/** The lexical answer as the programmatic stream: status, citations, text, done. */
function lexicalNdjsonResponse(answer: AskAnswer): Response {
  const encoder = new TextEncoder();
  const events: AskStreamEvent[] = [
    { type: "status", phase: "answering", message: PROGRESS_LABELS.answering, detail: "lexical" },
    ...answer.citations.map((citation): AskStreamEvent => ({ type: "citation", citation })),
    { type: "text", delta: answer.summary },
    { type: "done", answer },
  ];
  return new Response(encoder.encode(events.map(encodeAskEvent).join("")), {
    headers: { "content-type": "application/x-ndjson; charset=utf-8", "cache-control": "no-store" },
  });
}

function streamAskNdjson(args: Answering): Response {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    async start(controller) {
      let lastSentAt = Date.now();
      let phase: "loading_graph" | "answering" = "loading_graph";
      const send = (event: AskStreamEvent) => {
        lastSentAt = Date.now();
        try {
          controller.enqueue(encoder.encode(encodeAskEvent(event)));
        } catch {
          // Consumer closed the stream.
        }
      };
      const heartbeat = setInterval(() => {
        if (Date.now() - lastSentAt >= ASK_HEARTBEAT_MS) {
          send({ type: "status", phase, message: PROGRESS_LABELS[phase] });
        }
      }, ASK_HEARTBEAT_MS);
      try {
        send({ type: "status", phase: "loading_graph", message: PROGRESS_LABELS.loading_graph });
        const model = resolveAskModel();
        if (!model) {
          throw new AskModelMissingError();
        }
        const agent = await answeringAgent(args, (update) => send({ type: "status", ...update }));
        phase = "answering";
        send({ type: "status", phase: "answering", message: PROGRESS_LABELS.answering });
        const uiStream = await createAgentUIStream({
          agent,
          uiMessages: [toUiUserMessage(args.question)],
          abortSignal: args.request.signal,
          timeout: ASK_STREAM_TIMEOUT_MS,
        });
        const toolNames = new Map<string, string>();
        // The text of the step being read. What the model writes before a tool
        // call is working out loud; the answer is what it writes last.
        let textParts: string[] = [];
        let earlierText = "";
        let timedOut = false;
        let grounding = emptyGrounding();
        const seenCitations = new Set<string>();
        const studies = new Map<string, StudyFinding>();
        const evidence: string[] = [];
        const shown = new Set<string>();
        let read = false;
        for await (const chunk of uiStream) {
          if (args.request.signal.aborted) {
            throw new DOMException("Ask aborted", "AbortError");
          }
          if (chunk.type === "start-step" && textParts.length > 0) {
            earlierText = textParts.join("");
            textParts = [];
          }
          if (chunk.type === "text-delta" && chunk.delta) {
            textParts.push(chunk.delta);
            // Held back once documents were read one by one: it is checked first.
            if (!(read && answerCheckEnabled())) {
              send({ type: "text", delta: chunk.delta });
            }
          }
          if (chunk.type === "tool-input-start") {
            toolNames.set(chunk.toolCallId, chunk.toolName);
            send({ type: "tool", name: chunk.toolName, state: "start" });
          }
          if (chunk.type === "tool-input-available") {
            toolNames.set(chunk.toolCallId, chunk.toolName);
            send({ type: "tool", name: chunk.toolName, state: "start", input: chunk.input });
          }
          if (chunk.type === "tool-output-available") {
            const name = toolNames.get(chunk.toolCallId) ?? "tool";
            send({ type: "tool", name, state: "done", output: chunk.output });
            for (const study of studyFindingsFromOutput(chunk.output)) {
              studies.set(study.documentId, study);
            }
            const found = evidenceFromOutput(chunk.output);
            if (found) evidence.push(found);
            for (const id of documentsShown(chunk.output)) shown.add(id);
            read ||= readOneByOne(chunk.output);
            const next = groundingFromToolOutput(chunk.output);
            grounding = mergeGrounding(grounding, next);
            for (const citation of next.citations) {
              const key = `${citation.documentId}:${citation.quote}`;
              if (seenCitations.has(key)) {
                continue;
              }
              seenCitations.add(key);
              send({ type: "citation", citation });
            }
          }
          if (chunk.type === "error") {
            send({ type: "error", message: chunk.errorText, code: "model" });
          }
          // The caller is still there, so the time limit ended the answer.
          if (chunk.type === "abort" && !args.request.signal.aborted) {
            timedOut = true;
          }
        }
        // A question without an answer ends in an error, never in a `done`
        // that a caller could pass on as the graph's answer.
        let written = (textParts.join("") || earlierText).trim();
        let listed = [...studies.values()];
        if (written && read && answerCheckEnabled()) {
          send({ type: "status", phase: "answering", message: "Checking the answer against the documents" });
          ({ answer: written, studies: listed } = await checkedAnswer({ dataset: await args.dataset, question: args.question, answer: written, evidence, studies: listed, documentIds: shown, scope: args.scope, signal: args.request.signal }));
          send({ type: "text", delta: written });
        }
        // Every document read one by one that bears on the question follows the
        // answer with what it says, so none is left out however the answer is written.
        const appendix = written ? renderStudies(listed) : "";
        if (appendix) {
          send({ type: "text", delta: `\n\n${appendix}` });
        }
        const summary = appendix ? `${written}\n\n${appendix}` : written;
        if (timedOut) {
          send({
            type: "error",
            message: `The graph did not answer within ${ASK_STREAM_TIMEOUT_MS / 60_000} minutes.`,
            code: "timeout",
          });
          return;
        }
        if (!summary) {
          send({ type: "error", message: "The graph produced no answer to this question.", code: "no_answer" });
          return;
        }
        send({
          type: "done",
          answer: answerFromGrounding({
            question: args.question,
            mode: args.mode ?? grounding.mode ?? "hybrid",
            summary,
            scoped: isScoped(args.scope),
            billed: model.billed,
            grounding,
          }),
        });
      } catch (error) {
        if (isAbortError(error) || args.request.signal.aborted) {
          send({ type: "error", message: "Ask was aborted.", code: "aborted" });
        } else if (error instanceof AskModelMissingError) {
          send({ type: "error", message: error.message, code: "model_missing" });
        } else if (error instanceof AskHttpError) {
          send({ type: "error", message: error.message, code: error.code });
        } else {
          send({
            type: "error",
            message: error instanceof Error ? error.message : "Ask failed",
            code: "internal",
          });
        }
      } finally {
        clearInterval(heartbeat);
        controller.close();
      }
    },
  });
  return new Response(stream, {
    headers: {
      "content-type": "application/x-ndjson; charset=utf-8",
      "cache-control": "no-store",
      "x-flakegraph-ask-protocol": "ndjson-v1",
    },
  });
}

export function askErrorResponse(error: unknown): Response {
  if (error instanceof AskHttpError) {
    return Response.json({ error: error.message, code: error.code }, { status: error.status });
  }
  if (error instanceof AskModelMissingError) {
    return Response.json({ error: error.message, code: "model_missing" }, { status: 503 });
  }
  if (isAbortError(error)) {
    return Response.json({ error: "Ask was aborted.", code: "aborted" }, { status: 499 });
  }
  return Response.json(
    { error: error instanceof Error ? error.message : "Ask failed", code: "internal" },
    { status: 500 },
  );
}

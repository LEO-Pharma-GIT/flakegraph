import "server-only";

import type { LanguageModelV4, LanguageModelV4Content, LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { generateId, isStepCount, ToolLoopAgent, wrapLanguageModel, type LanguageModel } from "ai";
import { absenceCheck, FOLLOW_UP_CALL, followUpNote, type AbsenceCheck, type FollowUpCall } from "./absence-check";
import { AGENT_MAX_STEPS, ASK_ANSWER_BY_MS, ASK_ANSWER_MAX_OUTPUT_TOKENS } from "./constants";
import { dataTableOverview, dataTableReminder, dataTablesNamed, graphDataTables } from "./data-tables";
import { AskModelMissingError } from "./errors";
import { budgetedTools, EvidenceBudget } from "./evidence-budget";
import { answerModel, refusesForcedTool, resolveAskModel } from "./model";
import { classifyQuestion, scopeNote, spansDocuments, type QuestionScope } from "./question-scope";
import { repairToolInput } from "./repair-tool-input";
import { scopeDataset, scopedDocumentIds } from "./scope";
import { createAskTools, type AskQuestionContext, type AskToolSession } from "./tools";

export { AskModelMissingError } from "./errors";

const ANSWER_NOW =
  "Stop searching and write your final answer now from what the tools returned. Say plainly what you could not find or check.";
// The steps after the first that still ask for the documents to be read, before
// the model is left to choose: a few at most, each one tool call.
const MAX_READ_ATTEMPTS = 3;
// A question that asks for a number: a count, share, average or sample size.
const NUMBER_QUESTION =
  /\b(how many|how much|number of|share|percent|percentage|proportion|average|mean|median|total|count|sample size|n\s*=|respondents?)\b|%/i;
// The tools that find and compute from a data table's columns.
const DATA_TOOL_NAMES = ["findDataColumns", "queryDataTable"] as const;
// The tools that compute from data tables, and refuse a call they cannot run.
const DATA_QUERY_TOOLS = new Set(["queryDataTable", "sqlDataTables"]);
const RETRY_DATA_CALL =
  "A data tool refused your call, and its message shows what a valid call on that table looks like. Correct the call and run it again: the data, not a report's figure, answers a question about its rows.";
const READ_THE_DOCUMENT =
  "Read the document this question is about with readEachDocument: pass its documentId from the passages found, and the question as asked.";

/** A question already being classified, started as the request arrived. */
export interface ClassifiedQuestion {
  question: string;
  scope: Promise<QuestionScope>;
}

export function createAskAgent(session: AskToolSession & { classified?: ClassifiedQuestion }) {
  const model = resolveAskModel();
  if (!model) {
    throw new AskModelMissingError();
  }
  const writer = answerModel(model);
  const budget = new EvidenceBudget();
  const question: AskQuestionContext = {};
  const tools = budgetedTools(createAskTools({ ...session, question }), budget);
  const startedAt = Date.now();
  const data = graphDataTables(session.dataset);
  const dataScope = data ? scopedDocumentIds(session.dataset, session.scope) : undefined;
  const dataTables = data ? dataTableOverview(data, dataScope) : "";
  let reminded = false;
  // The follow-ups an answer that gave up too soon was held back for: each is made once.
  const followed = { read: false, search: false };
  let followUp: FollowUpCall | null = null;
  const documents = scopeDataset(session.dataset, session.scope);
  // A step limited to one tool still offers the data tools when the graph has
  // data tables: a question about a data file's numbers starts by finding its
  // columns as readily as by reading.
  const dataTools = dataTables ? DATA_TOOL_NAMES : [];
  const only = oneTool(model.languageModel, refusesForcedTool(model) ? "auto" : "required");
  const preferred = session.preferredMode
    ? `The operator selected retrieval mode "${session.preferredMode}". Pass that mode to searchGraph unless a different level is clearly required.`
    : "When you use searchGraph, omit mode so the planner can choose.";
  return new ToolLoopAgent({
    model: model.languageModel,
    instructions: `You answer questions about one FlakeGraph knowledge graph built from documents. Use tools; do not invent entities, relations, quotes or numbers.

Tools:
- searchPassages: the documents' own text, tables and charts included. Use it first for any fact, number, date, name or quote.
- findDocuments: the catalogue of documents with a card for each (what it is, covers and finds). Use it for questions about the documents themselves and to see which documents a question involves. A card is a summary, not the document: when a card fits what the question names - its date, meeting, place or topic - read that document before answering, and never say what a document does not hold from its card.
- countDocuments: filters and counts documents by their cards' typed fields - who prepared them and for whom, which organizations they discuss or cite, places, year, sampled groups, type - with a count per value when grouped.
- readEachDocument: reads several documents one by one for the same question. Use it whenever the answer spans documents: comparisons, "which", "how many", "all" or "every" questions, or a summary across them.
- searchGraph, searchEntities, searchRelations, getNeighborhood, searchCommunities: the extracted entities, relations and community themes.
- listDocuments, readDocumentEvidence, getEntityEvidence, getRelationEvidence: document ids and verbatim quotes for a known id.${
      dataTables
        ? `
- findDataColumns, queryDataTable, sqlDataTables: the data files' tables, one row per record - a respondent, sample, transaction or event. findDataColumns finds the columns a question is about; queryDataTable counts, averages, totals and compares their values; sqlDataTables runs one read-only SELECT for what queryDataTable cannot express (a ratio, a cross-tabulation of three columns, a join).

Data tables in this graph:
${dataTables}`
        : ""
    }

Rules:
- Call at least one retrieval tool before answering. If a search finds nothing, search again with other words before concluding the graph does not say.
- If the user names a document, find its exact id with findDocuments or listDocuments and pass it in documentIds. Do not guess ids.
- When the question names its source - a document, a plan, a meeting, a study, by title or by what it is and when - answer from that document first, and in full: every item it gives on the question stands in the answer's main part. What other documents add comes after, as theirs.
- For an answer that spans documents, account for every document that bears on it: name each one and what it says. Count by listing, never by estimate.
- Pass readEachDocument the question as the user asked it, with its rules - what counts, what is included or left out, which dates, places or groups - copied word for word, never restated tighter or looser. The reader is shown the user's own question beside yours, and its words decide.
- Before you call something not stated, unavailable or nonexistent, or reject the question's premise, read the documents that match what the question names - its wave, period, place or study - when a search, the catalogue or a data table's related documents listed them; and search the whole collection, not only the documents you named: what one table or document lacks, another may hold.
- Say what you could not find as not shown in what you read, naming what you read - never as not existing, or as absent from a document or the collection. A chart or picture whose values the text does not give (an image placeholder where a chart was) holds values you could not read: say so, rather than that the document gives none.
- Write an abbreviation as the documents write it. Give what it stands for only where a document spells it out; never from what you know or suppose.
- Give numbers exactly as the documents state them, with their units, base and period. A chart value marked as estimated from an image is approximate; say so.
- A question that can be answered yes or no opens with the one the evidence gives to the question as asked, and what follows it says the same: "No - it has no direct competitor", never "Yes - it has none".
- If the question assumes something a document states the opposite of - a study, a result, a number, a comparison - say so plainly in your first sentence, then answer only what the documents do support. Never answer as if a false assumption were true. An assumption the documents do not mention is not false: answer with what they do show, and say plainly what they do not cover. An assumption about what the collection holds stands when any document supports it: one document that does not mention it does not contradict it.
- Read the question in its plain sense, never more narrowly. A study qualifies when the documents show it did or covered what the question names, even as one part of a broader study or for one group among several; add no condition the question does not state. A question about what studies show together or consistently asks for what recurs across them, with their differences - not for identical results, or for one study that measured exactly that.
- Give something as a reason for, cause of or effect of something else only when a document presents it so. What holds people back from starting, extending or adopting something is not a reason they stop it, a preference for an alternative is not a switch away, and a change reported without a reason has none: say so.
- Documents that sit in one folder are usually one study, project or case. When a question counts studies, projects or cases, count folders, not files, list them, and say what you counted. When it counts or ranks documents by who prepared them, when, where or whom they sampled, take the number from countDocuments and name the documents. A total you state is the number of items you list: number the list, and count it again before you give the total.
- A copy is one document filed twice: the same text saved again in another folder or under another name. The tools name a document's copies with it ("Also filed as"). Count it once - as a report, a study and a folder - and accept either file as its source.
- If the documents do not contain the answer, say it is not in this graph. Never answer from general knowledge.${
      dataTables
        ? `
- When a question asks for a share, count, average, total or comparison across the rows a data table holds, compute it with queryDataTable after finding the columns with findDataColumns, and give the number with its base (n), what was counted and whether it is weighted. A question about raw data, respondents, records or measurements asks about a data table even when a report states a figure for it: compute the data's figure too. A report's own figure and the data's may differ: give both, each with its source.
- When a data tool refuses a call, its message shows a valid call for that table: correct the call and run it again. A refused call never ends the data work, and is no reason to answer from reports instead.
- When some rows of the group a question names have no value - not asked the question, or skipped it - the result gives each share over the rows that answered and over all rows in the group: report both bases.
- Compute over the population the question names. Add no filter it does not ask for: "the respondents" or "the customers" of a table are all its rows, even when a column splits them into kinds, and a table's description does not narrow them. If you do filter, give the unfiltered figure too and how many rows the filter left out.
- A code's label holds only in its own table: never decode one table's codes with another table's labels, even for a column of the same name. A table without a codebook has unlabelled codes; say so instead of guessing what a code means, and mark any meaning you infer, such as from a report's sample sizes, as inferred.
- To check a report's figure against the data, first find how the report defines it - a definitions, methodology or base page, or a footnote - and compute that definition: the item, the codes or threshold, and the base it names. The nearest-sounding column may measure something else.`
        : ""
    }
- Cite only what tools returned. Name entities exactly as returned. Keep answers concise.
- Write only the final answer as text. Do not narrate your searches or plans.
- A relation marked claimed is one its source claims or proposes, not an established finding; say so when your answer uses it.
- ${preferred}`,
    tools,
    repairToolCall: repairToolInput,
    maxOutputTokens: ASK_ANSWER_MAX_OUTPUT_TOKENS,
    stopWhen: isStepCount(AGENT_MAX_STEPS),
    // A question that runs out of steps, evidence or time still gets an answer
    // from what was found. The instruction goes last so the prompt keeps the
    // prefix the engine may already hold.
    prepareStep: async ({ stepNumber, steps, messages }) => {
      if (stepNumber === 0) {
        // Decided once, before any search: whether the answer must account
        // for document after document, and what the question takes for
        // granted. Such a question starts by reading the documents one by one.
        question.asked = lastUserText(messages);
        question.scope = await (session.classified?.question === question.asked.trim()
          ? session.classified.scope
          : classifyQuestion(question.asked, session.signal));
        const note = scopeNote(question.scope);
        // One about a single document starts from its text: a catalogue card
        // summarises a document, and an answer written from it alone denies
        // what the card leaves out.
        const first = spansDocuments(question.scope) ? "readEachDocument" : question.scope.scope === "one_document" ? "searchPassages" : null;
        // The first question of a conversation that spans documents is read
        // without asking a model for the call: with nothing before it to take
        // documents from, its call is the question as asked, which the tool
        // reads for whatever wording it is sent. A later question may name
        // documents an earlier answer gave, so its model still makes the call.
        const asked = question.asked.trim();
        if (first === "readEachDocument" && asked && !messages.some((message) => message.role === "assistant")) {
          return {
            model: readingFirst(asked),
            // Kept for the steps after it, as the model's own call would be.
            ...(note ? { messages: [...messages, { role: "user", content: note }] } : {}),
          };
        }
        if (first) {
          return {
            ...only(first, dataTools),
            ...(note ? { messages: [...messages, { role: "user", content: note }] } : {}),
          };
        }
        return note ? { messages: [...messages, { role: "user", content: note }] } : undefined;
      }
      // Whichever tool it called first, a question whose answer spans documents
      // reads them one by one, and one about a single document reads it once
      // its passages show which document that is: one search answers the part
      // its words name and misses the rest. An engine may call another tool
      // than the one a step is limited to - Inkling's does for one question in
      // four - so the read is asked for again until it is made.
      const scope = question.scope;
      const read = !scope ? null : spansDocuments(scope) ? scopeNote(scope) : scope.scope === "one_document" ? READ_THE_DOCUMENT : null;
      const made = steps.some((step) => step.toolCalls.some((call) => call.toolName === "readEachDocument"));
      if (read && !made && stepNumber <= MAX_READ_ATTEMPTS) {
        return {
          ...only("readEachDocument"),
          messages: [...messages, { role: "user", content: read }],
        };
      }
      // A data file read as text shows its description, not its values, and
      // finding its columns computes nothing: once the documents read or the
      // columns found include a data table and no number has been computed
      // from one, the agent is reminded once that it can be.
      const inTime = !budget.spent && Date.now() - startedAt < ASK_ANSWER_BY_MS;
      if (data && !reminded && inTime && stepNumber < AGENT_MAX_STEPS - 2) {
        // Calls that ran: one refused for its input computes nothing.
        const results = steps.flatMap((step) => step.toolResults.map((result) => ({ toolName: String(result.toolName), output: result.output })));
        // A report's figure is checked against its data for a question about numbers.
        const quantitative = Boolean(question.scope?.counts) || NUMBER_QUESTION.test(question.asked ?? "");
        const tables = dataTablesNamed(data, results, dataScope, { quantitative });
        // A call refused for its form computed nothing either, and a model
        // that saw one tends to leave the data for the reports: it is told
        // to correct the call and run it again.
        const refused = results.some((result) => DATA_QUERY_TOOLS.has(result.toolName) && refusedDataCall(result.output));
        const computed = results.some((result) => result.toolName === "queryDataTable" && !refusedDataCall(result.output));
        if ((tables.length > 0 || refused) && !computed) {
          reminded = true;
          const content = [tables.length > 0 ? dataTableReminder(tables, data, dataScope) : null, refused ? RETRY_DATA_CALL : null].filter(Boolean).join("\n\n");
          return { model: writer, messages: [...messages, { role: "user", content }] };
        }
      }
      // An answer written after a follow-up is told why its first one was held back.
      const told =
        followUp && steps.at(-1)?.toolCalls.some((call) => call.toolCallId.startsWith(FOLLOW_UP_CALL))
          ? [{ role: "user" as const, content: followUpNote(followUp) }]
          : [];
      const lastStep = stepNumber >= AGENT_MAX_STEPS - 1;
      if (!lastStep && inTime) {
        // An answer that says something is missing while the documents that
        // would show it went unread, or rejects the question's premise from
        // documents searched by name alone, is held back once for them - while
        // there are steps left to read them and write it again.
        const check =
          stepNumber < AGENT_MAX_STEPS - 2 && !budget.spent
            ? absenceCheck({
                dataset: documents,
                question: question.asked ?? "",
                scope: question.scope,
                results: steps.flatMap((step) => step.toolResults.map((result) => ({ toolName: String(result.toolName), input: result.input, output: result.output }))),
                made: followed,
              })
            : null;
        const held = (call: FollowUpCall) => {
          followUp = call;
          followed[call.toolName === "readEachDocument" ? "read" : "search"] = true;
        };
        const model = check && typeof writer !== "string" ? holdingAnswer(writer, check, held) : writer;
        return { model, ...(told.length ? { messages: [...messages, ...told] } : {}) };
      }
      return { model: writer, toolChoice: "none", messages: [...messages, ...told, { role: "user", content: ANSWER_NOW }] };
    },
  });
}


/**
 * A step that must call one tool is offered only that tool - and, on a first
 * step in a graph with data tables, the tools that compute from them - and
 * required to call one. Where the endpoint refuses a forced choice the step
 * only offers the one tool, with the instruction that asks for it.
 *
 * The tool is narrowed in what the model is sent, not in the tools the step
 * accepts: an engine may stream past a forced choice, as vLLM does for some
 * models, and a model that only chooses may still call a tool the
 * instructions name, as Claude does - such a call runs instead of failing as
 * an unknown tool, and the read is asked for again. Required to call the one
 * tool by name, the stream would also report the step as failed, and the
 * answer lose its check.
 */
function oneTool(model: LanguageModel, toolChoice: "required" | "auto") {
  const offering = new Map<string, LanguageModel>();
  return <T extends string>(toolName: T, also: readonly T[] = []) => {
    const names = [toolName, ...also];
    if (typeof model === "string") {
      // A model named by id is not wrapped: the step itself is narrowed.
      return { toolChoice, activeTools: names };
    }
    const key = names.join(",");
    if (!offering.has(key)) {
      const offered = new Set<string>(names);
      offering.set(
        key,
        wrapLanguageModel({
          model,
          middleware: { transformParams: async ({ params }) => ({ ...params, tools: params.tools?.filter((tool) => offered.has(tool.name)) }) },
        }),
      );
    }
    return { toolChoice, model: offering.get(key)! };
  };
}

/**
 * The writer, with an answer that gave up too soon held back (absence-check.ts).
 * A step that writes text and calls no tool is the answer: its text is held
 * until it ends and, when the check finds it gave up on what is still to be
 * read or searched, replaced with that call, which runs as the model's own
 * would; the next step writes the answer again. A step that calls a tool
 * streams as written. Only a step that could be held back holds its text: the
 * check is made only where there is somewhere to send it.
 */
function holdingAnswer(model: Exclude<LanguageModel, string>, check: AbsenceCheck, onFollowUp: (call: FollowUpCall) => void): LanguageModel {
  const replace = (text: string) => {
    const call = check.check(text);
    if (!call) return null;
    onFollowUp(call);
    return { type: "tool-call" as const, toolCallId: `${FOLLOW_UP_CALL}${generateId()}`, toolName: call.toolName, input: JSON.stringify(call.input) };
  };
  return wrapLanguageModel({
    model,
    middleware: {
      wrapGenerate: async ({ doGenerate }) => {
        const result = await doGenerate();
        if (result.content.some((part) => part.type === "tool-call")) return result;
        const call = replace(result.content.flatMap((part) => (part.type === "text" ? [part.text] : [])).join(""));
        if (!call) return result;
        const content: LanguageModelV4Content[] = [...result.content.filter((part) => part.type === "reasoning"), call];
        return { ...result, content, finishReason: { unified: "tool-calls", raw: result.finishReason.raw } };
      },
      wrapStream: async ({ doStream }) => {
        const result = await doStream();
        const held: LanguageModelV4StreamPart[] = [];
        let text = "";
        let calling = false;
        const release = (controller: TransformStreamDefaultController<LanguageModelV4StreamPart>) => {
          for (const part of held.splice(0)) controller.enqueue(part);
        };
        const stream = result.stream.pipeThrough(
          new TransformStream<LanguageModelV4StreamPart, LanguageModelV4StreamPart>({
            transform(part, controller) {
              if (calling) {
                controller.enqueue(part);
              } else if (part.type === "text-start" || part.type === "text-delta" || part.type === "text-end") {
                held.push(part);
                if (part.type === "text-delta") text += part.delta;
              } else if (part.type === "tool-input-start" || part.type === "tool-call") {
                calling = true;
                release(controller);
                controller.enqueue(part);
              } else if (part.type === "finish") {
                const call = replace(text);
                if (call) {
                  held.length = 0;
                  controller.enqueue(call);
                  controller.enqueue({ ...part, finishReason: { unified: "tool-calls", raw: part.finishReason.raw } });
                } else {
                  release(controller);
                  controller.enqueue(part);
                }
              } else {
                controller.enqueue(part);
              }
            },
            flush: release,
          }),
        );
        return { ...result, stream };
      },
    },
  });
}

/**
 * A step that calls readEachDocument for the question as asked and asks no
 * model: the call a model made to make it would make, without the wait for
 * its prompt to be read. The call runs, streams and counts as the model's
 * would.
 */
function readingFirst(question: string): LanguageModelV4 {
  const call = { type: "tool-call" as const, toolCallId: `read-${generateId()}`, toolName: "readEachDocument", input: JSON.stringify({ question }) };
  const finishReason = { unified: "tool-calls" as const, raw: undefined };
  const usage = {
    inputTokens: { total: 0, noCache: 0, cacheRead: undefined, cacheWrite: undefined },
    outputTokens: { total: 0, text: 0, reasoning: undefined },
  };
  return {
    specificationVersion: "v4",
    provider: "flakegraph",
    modelId: "read-each-document",
    supportedUrls: {},
    doGenerate: async () => ({ content: [call], finishReason, usage, warnings: [] }),
    doStream: async () => ({
      stream: new ReadableStream<LanguageModelV4StreamPart>({
        start(controller) {
          controller.enqueue({ type: "stream-start", warnings: [] });
          controller.enqueue(call);
          controller.enqueue({ type: "finish", finishReason, usage });
          controller.close();
        },
      }),
    }),
  };
}

/** The text of the last thing the user said, which is the question being answered. */
function lastUserText(messages: readonly { role: string; content: unknown }[]): string {
  const last = [...messages].reverse().find((message) => message.role === "user");
  if (!last) {
    return "";
  }
  if (typeof last.content === "string") {
    return last.content;
  }
  return Array.isArray(last.content)
    ? last.content
        .map((part) => (part && typeof part === "object" && "text" in part ? String(part.text) : ""))
        .join(" ")
    : "";
}

/** Whether a data tool's result is its refusal of a call it could not run. */
function refusedDataCall(output: unknown): boolean {
  return typeof output === "object" && output !== null && (output as { code?: unknown }).code === "INVALID_DATA_QUERY";
}

import { streamText } from "ai";
import { errorMessage } from "./errors";
import { answerModel, resolveAskModel } from "./model";
import { numbersIn } from "./per-document";

/**
 * A written answer checked against the evidence it was written from: corrected
 * where it goes beyond it, completed where it leaves out what the question asks.
 *
 * Writing one answer from many documents' findings is where a model overclaims -
 * an expectation becomes a result, one study's finding becomes general, a total
 * drifts from the list it sums - and where it passes over findings. Going
 * through the evidence once more with the answer at hand is a narrower task than
 * writing, and a model does it better than it avoids the mistake while writing.
 * One call writes the answer again with only those places changed; any failure
 * keeps the answer as it was.
 *
 * It runs for answers written from documents read one by one, against
 * everything the writer was shown; `FLAKEGRAPH_ASK_CHECK=off` turns it off.
 */

// Above the findings budget, with room for what searches showed besides; all
// of it was already before the writer, so it fits what the writer could read.
const MAX_EVIDENCE_CHARACTERS = 400_000;
const CHECK_TIMEOUT_MS = 20 * 60_000;
const CHECK_MAX_OUTPUT_TOKENS = 12_000;
// Under this an answer is a line at most, and the check may write a full one:
// a model now and then ends on "I will do that" with every finding before it.
const LINE_CHARACTERS = 80;

const CHECK_SYSTEM = `You check, correct and complete an answer against the evidence it was written from: what a reader found in each document, each fact marked with its kind - result, expectation, reaction, conclusion, cited, method - and the document's own words, and the passages and quotes searches returned.

Find every place the answer goes beyond or against that evidence:
- unsupported: it states something no finding supports - a figure the answer works out from findings, saying how, is supported when its arithmetic holds;
- overstated: the finding is an expectation, a reaction to something shown or tested, a document's conclusion, a cited claim, or one document's result, but the answer states it as an observed result or as holding generally;
- unsupported cause: it gives something as a reason for, cause of or effect of something else where no finding presents it so - what holds people back from starting or extending something, or a preference for an alternative, is not a reason they stop or leave it;
- wrong detail: a number, date, place, group, source or attribution differs from the finding's;
- wrong opening: it opens with yes where what it goes on to say is no, or the other way round;
- guessed long form: it says what an abbreviation stands for though no finding spells it out - keep the abbreviation, drop the long form;
- named source passed over: the question names a document, plan or meeting, and an item that document gives on the question is missing from the main part;
- wrong count: a total that does not match the items the answer itself lists, or the documents the evidence counts - recount the items the evidence holds first; a total that drops items the evidence supports is not a correction;
- denied: it says the documents do not cover or support something a finding states, or rejects the question or one of its assumptions although findings support it;
- missing after all: under "Searched again" stand passages found after the answer was written, each under the sentence that says something is missing. Where one states that very thing - the same product, place, group and date - give what it states, with its document, in place of the sentence and of any figure or date the answer worked out or put forward instead; where none does, the sentence stands;
- absent: it says something does not exist, is not stated, or is missing from a document or the collection, where the evidence only shows it was not found in what was read - say it is not shown in the documents read, naming them; a chart or picture the evidence gives as an image placeholder holds values that could not be read, not none. A document whose catalogue card alone was shown was not read: take out what the answer says it lacks, and say it was found but not read;
- narrowed: it reads the question more strictly than it says - excludes a document, study or item that the findings show does or covers what the question names (as one part of a broader study, or for one group among several), or demands identical results where the question asks what recurs. Leaving out of a list or count one that only gives context or mentions it is not narrowing.

Then go through the evidence document by document, those listed first above all, and find every point the question asks for that the answer leaves out: what a document concludes, recommends or warns of on just that, a difference it found between the groups, places, products or times the question is about, a driver or a limit of what it asks about, what speaks against it. What the documents say of other things is no such point.

Write the answer with those places corrected and those points added, each to the section it belongs to, in one or two sentences with its numbers and document; nothing that does not answer the question, nothing the answer already says. Correct an opening that does not answer the question as the evidence does. Otherwise keep the answer: its structure, headings, wording, document names and every other claim. Write only the answer, from its first line, with no note on what changed; where it holds and leaves nothing out, write it out as it is.`;

/**
 * What a tool output put before the writer, as text - findings, cards, counts,
 * passages, quotes; null when it showed none. The check sees all of it: a
 * claim the writer took from a passage it searched for is supported, though no
 * reading's findings state it.
 */
export function evidenceFromOutput(output: unknown): string | null {
  if (!output || typeof output !== "object") return null;
  const value = output as { text?: unknown; passages?: unknown; citations?: unknown };
  const parts: string[] = typeof value.text === "string" && value.text.trim() ? [value.text] : [];
  for (const item of [value.passages, value.citations].flatMap((list) => (Array.isArray(list) ? list : []))) {
    const { documentName, pageNumber, text, quote } = (item ?? {}) as Record<string, unknown>;
    const body = typeof text === "string" ? text : typeof quote === "string" ? quote : "";
    if (body.trim()) parts.push(`${typeof documentName === "string" ? documentName : "a document"}${typeof pageNumber === "number" ? ` p${pageNumber}` : ""}: ${body}`);
  }
  return parts.length ? parts.join("\n") : null;
}

/** Whether a tool output read documents one by one: the answers written from such readings are the ones checked. */
export function readOneByOne(output: unknown): boolean {
  return Boolean(output && typeof output === "object" && Array.isArray((output as { studies?: unknown }).studies));
}

export function answerCheckEnabled(): boolean {
  return (process.env.FLAKEGRAPH_ASK_CHECK ?? "").trim().toLowerCase() !== "off";
}

/**
 * Whether a checked answer still is the answer: near its length, unless that
 * was a line, with most of its headings. A model that has used up its thinking goes on thinking where
 * the answer should be, and writes notes on it, with the answer after them or
 * without.
 */
function keepsAnswer(checked: string, answer: string): boolean {
  const headings = answer.match(/^#.*$/gm) ?? [];
  const lines = new Set(checked.split("\n").map((line) => line.trim()));
  const kept = headings.filter((heading) => lines.has(heading.trim())).length;
  const length = checked.length / answer.trim().length;
  const line = headings.length === 0 && answer.trim().length < LINE_CHARACTERS;
  return length >= 0.5 && (line || length <= 2) && kept >= headings.length * 0.5;
}

// More than these and the list says that the two were compared wrongly, not that the answer is.
const MAX_UNSEEN_NUMBERS = 30;

/** The numbers an answer gives, as written, that its question and evidence hold nowhere. */
export function unseenNumbers(answer: string, source: string): string[] {
  const known = numbersIn(source);
  const written = answer.match(/\d[\d.,\u202f\u00a0]*\d/g) ?? [];
  return [...new Set(written)].filter((number) => [...numbersIn(number)].some((digits) => !known.has(digits)));
}

/** The answer, corrected and completed from the evidence. */
export async function checkAnswer(args: {
  question: string;
  answer: string;
  evidence: readonly string[];
  /** What was found by searching for what the answer says is missing (absence-search.ts). */
  searchedAgain?: string | null;
  signal?: AbortSignal;
}): Promise<string> {
  const model = resolveAskModel();
  const evidence = args.evidence.join("\n\n").slice(0, MAX_EVIDENCE_CHARACTERS);
  if (!model || !args.answer.trim() || !evidence.trim()) {
    return args.answer;
  }
  // Compared in code: a total added up wrong looks as sound as one that is right.
  const unseen = unseenNumbers(args.answer, `${args.question}\n${evidence}\n${args.searchedAgain ?? ""}`).slice(0, MAX_UNSEEN_NUMBERS);
  const compared = unseen.length
    ? `\n\nNumbers in the answer that stand nowhere in the evidence: ${unseen.join("; ")}. Keep one only when it follows from figures the answer gives beside it - work it out again, over exactly those figures; else take it out with what is said of it.`
    : "";
  const again = args.searchedAgain ? `\n\nSearched again for what the answer says is missing:\n${args.searchedAgain}` : "";
  const timeout = AbortSignal.timeout(CHECK_TIMEOUT_MS);
  try {
    // Streamed although it is returned whole, as the answer itself is: a long
    // one sends nothing until it ends, and fetch gives up on a silent response.
    const checked = streamText({
      model: answerModel(model),
      maxOutputTokens: CHECK_MAX_OUTPUT_TOKENS,
      abortSignal: args.signal ? AbortSignal.any([args.signal, timeout]) : timeout,
      instructions: CHECK_SYSTEM,
      prompt: `Question: ${args.question}\n\nEvidence:\n${evidence}${again}\n\nAnswer:\n${args.answer}${compared}`,
      onError: () => undefined,
    });
    const text = (await checked.text).trim();
    // One cut off where the model ran out of room - its output limit or what
    // the evidence left of the context - is not one: keep the answer as written.
    return (await checked.finishReason) !== "length" && keepsAnswer(text, args.answer) ? text : args.answer;
  } catch (error) {
    args.signal?.throwIfAborted();
    console.warn(`Ask: the answer could not be checked and is kept as written: ${errorMessage(error)}`);
    return args.answer;
  }
}

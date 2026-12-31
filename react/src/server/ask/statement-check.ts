import { streamText } from "ai";
import type { GraphDataset } from "../protocol/schema";
import { errorMessage } from "./errors";
import { answerModel, resolveAskModel } from "./model";
import { chunkText, passageIndex } from "./passages";
import { numbersIn, type StudyFinding } from "./per-document";
import { scopedChunkIds } from "./scope";
import { asNumber, asString } from "./score";
import { leadsIn, statementsOf, withChanges, type Statement } from "./statements";
import type { AskScope } from "./types";

/**
 * An answer's statements, and those of the findings listed after it, each held
 * against the pages it rests on, and those that answer nothing asked taken out.
 *
 * Read as a whole beside all its evidence (answer-check.ts), an answer hides
 * small slips: a figure under the wrong group, two findings run into one, one
 * place's terms given to another. One statement beside the few pages closest
 * to it leaves nothing to hide behind. And an answer carries much that nobody
 * asked for, each remark one more chance of a slip and one more thing to read.
 *
 * The model only judges; code makes the change, on that statement alone, so
 * every other word stays as it was. Any failure keeps the answer as it was.
 */

const CONCURRENCY = 16;
// Checked at most, in the order they stand; the rest stay as written.
const MAX_STATEMENTS = 80;
// Sorted in one call: a longer list and the model loses count.
const SORTED_TOGETHER = 60;
const PAGES = 6;
const PAGE_CHARACTERS = 5_000;
const FACTS = 10;
const FACT_CHARACTERS = 600;
const CALL_TIMEOUT_MS = 4 * 60_000;
const SORT_MAX_OUTPUT_TOKENS = 4_000;
const CHECK_MAX_OUTPUT_TOKENS = 2_000;

const SORT_SYSTEM = `You are given a question and the numbered statements of an answer to it. Find the statements that could be cut without the person who asked missing anything they asked for.

First work out what the question asks for: its subject, and how wide it is. A question for the findings, takeaways, reasons, differences or recommendations of something asks for all of them: every finding on that subject is ASKED, whatever its number. A statement that answers part of the question, or shows that an assumption of the question is wrong, is ASKED.
Then give each statement one word:
ASKED - as above.
SUPPORT - its source, date, base or definition, or a caveat that changes how the asked part is to be read.
ASIDE - it is about another place, product, group, period or measure than the question names, or it is background, a remark on how documents or copies differ in something the question does not ask, or a repeat of an earlier statement under the same heading.
When in doubt between ASKED and ASIDE, choose ASKED. An answer always has at least one ASKED statement.
End with one line per statement, its number and the word, such as "3 ASIDE".`;

const CHECK_SYSTEM = `One statement from an answer is checked against the evidence it was written from: facts a reader noted from the documents, each with the document's own words, and the text of the pages they stand on.

Split the statement into its separate claims: each figure with what it measures, its group, place, product and date; each comparison; each cause; each thing said to be so. Check every claim against the evidence. Typical mistakes: a figure put to another group, measure, wave, place or product than the page gives it for; two findings run into one, so that what the page says of one thing is said of both; what a document says of one place, product or illness said of another; a plan, target or expectation stated as done; a cause or a ranking the page does not state; a share of one base said of another.

Reply in this form, and nothing else:
CLAIMS: one line per claim, with the words of the evidence that decide it, or "nothing found".
VERDICT: SUPPORTED when every claim holds; WRONG when the evidence says something else on a claim; UNSUPPORTED when the evidence covers the very subject of a claim and does not bear the claim out; NOT COVERED when the evidence shown simply does not hold the page or passage the claim would come from. The gravest one decides, in this order: WRONG, UNSUPPORTED, NOT COVERED, SUPPORTED. A heading or a line that only leads into a list makes no claim: SUPPORTED.
CORRECTED: only for WRONG and UNSUPPORTED: the statement with that claim corrected as the evidence says or taken out, and every other word kept.
Wording, rounding and shortening are no mistakes. A statement that sums up several documents is supported when they show it.`;

interface Fact {
  documentId: string | null;
  documentName: string;
  text: string;
  words: Set<string>;
}

interface Page {
  documentId: string;
  documentName: string;
  page: number | null;
  text: string;
  words: Set<string>;
}

const wordsOf = (text: string): Set<string> =>
  new Set((text.toLowerCase().match(/[\p{L}\p{N}]+(?:[.,]\d+)*/gu) ?? []).filter((word) => word.length > 2 || /\d/.test(word)));

/** The statements of an answer no reader asked for, by position; none when the model names no statement as asked. */
export function asidesIn(reply: string, count: number): Set<number> {
  const words = new Map<number, string>();
  for (const match of reply.matchAll(/^\W*(\d+)\W+(ASKED|SUPPORT|ASIDE)\b/gm)) words.set(Number(match[1]) - 1, match[2]!);
  const asked = [...words].some(([at, word]) => at < count && word === "ASKED");
  return new Set(asked ? [...words].filter(([at, word]) => at < count && word === "ASIDE").map(([at]) => at) : []);
}

/**
 * What a check's reply puts in a statement's place; null when it stands. A
 * claim the evidence contradicts may be corrected with what the evidence says;
 * one it does not bear out may only be taken out, never rewritten.
 */
export function correctionIn(reply: string, statement: string, evidence: string): string | null {
  const verdict = /VERDICT\W*(SUPPORTED|WRONG|UNSUPPORTED|NOT COVERED)/.exec(reply)?.[1];
  if (verdict !== "WRONG" && verdict !== "UNSUPPORTED") return null;
  const corrected = (/CORRECTED\W*?[:\n]\s*([\s\S]*)$/.exec(reply)?.[1] ?? "").trim().split("\n")[0]!.trim();
  if (!corrected || corrected === statement) return null;
  const length = corrected.length / statement.length;
  if (length < 0.25 || length > 1.4) return null;
  // Notes on the evidence are not a statement about the documents' subject.
  if (/\b(?:evidence|statement|verif\w+|claims?)\b/i.test(corrected) && !/\b(?:evidence|statement|verif\w+|claims?)\b/i.test(statement)) return null;
  // A table row stays one of the same table.
  const cells = (text: string) => (text.startsWith("|") ? text.split("|").length : 0);
  if (cells(corrected) !== cells(statement)) return null;
  const marks = (text: string) => (text.match(/\*\*/g)?.length ?? 0) % 2;
  if (marks(corrected) !== marks(statement)) return null;
  const known = numbersIn(`${statement}\n${evidence}`);
  if ([...numbersIn(corrected)].some((number) => !known.has(number))) return null;
  if (verdict === "UNSUPPORTED") {
    const said = wordsOf(statement);
    const added = [...wordsOf(corrected)].filter((word) => !said.has(word));
    if (added.length > 2) return null;
  }
  return corrected;
}

/** The facts readings noted, as the writer was shown them: under each document's heading, one a line. */
function factsIn(evidence: readonly string[]): Fact[] {
  const facts: Fact[] = [];
  let documentName = "";
  let documentId: string | null = null;
  for (const line of evidence.join("\n").split("\n")) {
    if (line.startsWith("### ")) {
      documentName = line.slice(4).replace(/ \([\w-]+\).*$/, "");
      documentId = / \(([\w-]+)\)/.exec(line.slice(4 + documentName.length))?.[1] ?? null;
    } else if (/^- \[p\d/.test(line)) facts.push({ documentId, documentName, text: line.slice(2), words: wordsOf(`${documentName} ${line}`) });
  }
  return facts;
}

/** The pages of the documents an answer was written from, each with all its passages. */
function pagesOf(dataset: GraphDataset, documentIds: ReadonlySet<string>, scope?: AskScope): Page[] {
  const index = passageIndex(dataset);
  const allowed = scopedChunkIds(dataset, scope);
  const pages = new Map<string, { page: Omit<Page, "words" | "text">; parts: Array<{ order: number; text: string }> }>();
  dataset.chunks.forEach((chunk, position) => {
    const documentId = index.documentIds[index.documentOf[position]!]!;
    if (!documentIds.has(documentId) || (allowed && !allowed.has(index.chunkIds[position]!))) return;
    const number = chunk.page_number == null ? null : asNumber(chunk.page_number, 0);
    // Without pages, a passage stands for itself.
    const key = `${documentId}\u0000${number ?? asString(chunk.id ?? chunk.chunk_id)}`;
    const held = pages.get(key) ?? { page: { documentId, documentName: index.documentNames[index.documentOf[position]!]!, page: number }, parts: [] };
    held.parts.push({ order: asNumber(chunk.chunk_index, position), text: chunkText(chunk) });
    pages.set(key, held);
  });
  return [...pages.values()].map(({ page, parts }) => {
    const text = parts.sort((left, right) => left.order - right.order).map((part) => part.text).join("\n");
    return { ...page, text, words: wordsOf(text) };
  });
}

/** How much a word tells one text from the others; a number tells more than a word. */
function weights(texts: ReadonlyArray<{ words: Set<string> }>): (word: string) => number {
  const counts = new Map<string, number>();
  for (const { words } of texts) for (const word of words) counts.set(word, (counts.get(word) ?? 0) + 1);
  return (word) => Math.log(1 + texts.length / (1 + (counts.get(word) ?? 0))) * (/\d/.test(word) ? 1.5 : 1);
}

function shared(from: ReadonlySet<string>, words: ReadonlySet<string>, weight: (word: string) => number): number {
  let sum = 0;
  for (const word of from) if (words.has(word)) sum += weight(word);
  return sum;
}

/** The page numbers a statement cites: "p. 4", "pp. 4, 6", "p12-14". */
export function citedPages(text: string): Set<number> {
  const cited = new Set<number>();
  for (const match of text.matchAll(/\b(?:pp?\.? ?|pages? )(\d+(?:(?:, ?p?\.? ?|[–-]| and )\d+)*)/gi)) {
    for (const number of match[1]!.match(/\d+/g) ?? []) cited.add(Number(number));
  }
  return cited;
}

/**
 * What one statement is checked against: the facts and the pages closest to
 * it, those it cites first; of one document when the statement is about it.
 */
export function evidenceFinder(dataset: GraphDataset, evidence: readonly string[], documentIds: ReadonlySet<string>, scope?: AskScope) {
  const facts = factsIn(evidence);
  const pages = pagesOf(dataset, documentIds, scope);
  const factWeight = weights(facts);
  const pageWeight = weights(pages);
  return (statement: Statement, documentId?: string): string => {
    const own = <T extends { documentId: string | null }>(items: readonly T[]) => (documentId ? items.filter((item) => item.documentId === documentId) : items);
    const words = wordsOf(statement.text);
    const around = new Set([...wordsOf(`${statement.heading} ${statement.before}`)].filter((word) => !words.has(word)));
    const total = [...words].reduce((sum, word) => sum + pageWeight(word), 0) || 1;
    const cited = citedPages(statement.text);
    const said = `${statement.heading} ${statement.before} ${statement.text}`.toLowerCase();
    const named = new Set(pages.filter((page) => said.includes(page.documentName.toLowerCase().replace(/\.\w+$/, ""))).map((page) => page.documentId));
    const rank = (page: Page) =>
      (shared(words, page.words, pageWeight) + 0.3 * shared(around, page.words, pageWeight)) / total +
      (page.page !== null && cited.has(page.page) && (named.size === 0 || named.has(page.documentId)) ? 0.5 : 0) +
      (named.has(page.documentId) ? 0.2 : 0);
    const top = <T>(items: readonly T[], score: (item: T) => number, count: number) =>
      items
        .map((item) => ({ item, score: score(item) }))
        .sort((left, right) => right.score - left.score)
        .slice(0, count)
        .filter(({ score: held }) => held > 0)
        .map(({ item }) => item);
    const factLines = top(own(facts), (fact) => shared(words, fact.words, factWeight), FACTS).map((fact) => `- ${`${fact.documentName}: ${fact.text}`.slice(0, FACT_CHARACTERS)}`);
    const pageTexts = top(own(pages), rank, PAGES).map((page) => `=== ${page.documentName}${page.page === null ? "" : ` p${page.page}`}\n${page.text.slice(0, PAGE_CHARACTERS)}`);
    return `Facts:\n${factLines.join("\n")}\n\nPages:\n${pageTexts.join("\n\n")}`;
  };
}

/** What the statement check did to an answer. */
export interface CheckedStatements {
  answer: string;
  statements: number;
  takenOut: string[];
  corrected: Array<{ from: string; to: string }>;
}

interface Checking {
  dataset: GraphDataset;
  question: string;
  evidence: readonly string[];
  documentIds: ReadonlySet<string>;
  scope?: AskScope;
  signal?: AbortSignal;
}

/** The answer with its slips corrected statement by statement, and what the question does not ask for taken out. */
export async function checkStatements(args: Checking & { answer: string }): Promise<CheckedStatements> {
  const checked = await checkTexts(args, [{ text: args.answer }], { sortFirst: false });
  const answer = checked?.texts[0]?.trim();
  return checked && answer ? { answer, ...checked.done } : { answer: args.answer, statements: 0, takenOut: [], corrected: [] };
}

/**
 * The findings listed after an answer, checked alike, each against its own
 * document. One with nothing left on the question keeps its document's name.
 */
export async function checkStudies(args: Checking, studies: readonly StudyFinding[]): Promise<StudyFinding[]> {
  const checked = await checkTexts(
    args,
    studies.map((study) => ({ text: study.answer, heading: study.documentName, documentId: study.documentId })),
    { sortFirst: true },
  );
  return checked ? studies.map((study, at) => ({ ...study, answer: checked.texts[at]!.trim() })) : [...studies];
}

interface Part {
  text: string;
  /** What it stands under, when the text does not say. */
  heading?: string;
  /** The document it is about, when it is about one. */
  documentId?: string;
}

/** Texts with their statements checked; null when that failed, so they stay as written. */
async function checkTexts(args: Checking, parts: readonly Part[], options: { sortFirst: boolean }) {
  try {
    return await checkEach(args, parts, options);
  } catch (error) {
    args.signal?.throwIfAborted();
    console.warn(`Ask: the answer's statements could not be checked and are kept as written: ${errorMessage(error)}`);
    return null;
  }
}

async function checkEach(args: Checking, parts: readonly Part[], { sortFirst }: { sortFirst: boolean }) {
  const model = resolveAskModel();
  const byPart = parts.map((part) => statementsOf(part.text).map((statement) => ({ ...statement, heading: statement.heading || (part.heading ?? "") })));
  const all = byPart.flatMap((statements, part) => statements.map((statement, at) => ({ statement, part, at })));
  if (!model || all.length === 0) return null;
  const ask = async (instructions: string, prompt: string, maxOutputTokens: number): Promise<string> => {
    const timeout = AbortSignal.timeout(CALL_TIMEOUT_MS);
    const result = streamText({
      model: answerModel(model),
      maxOutputTokens,
      abortSignal: args.signal ? AbortSignal.any([args.signal, timeout]) : timeout,
      instructions,
      prompt,
      onError: () => undefined,
    });
    const text = (await result.text).trim();
    return (await result.finishReason) === "length" ? "" : text;
  };
  let failed: unknown;
  const orNothing = async (reply: Promise<string>): Promise<string> => {
    try {
      return await reply;
    } catch (error) {
      args.signal?.throwIfAborted();
      failed ??= error;
      return "";
    }
  };
  const asides = new Set<number>();
  const sort = async (from: number) => {
    const together = all.slice(from, from + SORTED_TOGETHER);
    const numbered = together.map(({ statement }, at) => `${at + 1}. ${statement.heading ? `[${statement.heading}] ` : ""}${statement.text}`);
    const reply = await orNothing(ask(SORT_SYSTEM, `Question: ${args.question}\n\nStatements:\n${numbered.join("\n")}`, SORT_MAX_OUTPUT_TOKENS));
    for (const at of asidesIn(reply, together.length)) asides.add(from + at);
  };
  const sorting = all.length > 1 ? Promise.all(Array.from({ length: Math.ceil(all.length / SORTED_TOGETHER) }, (_, batch) => sort(batch * SORTED_TOGETHER))) : Promise.resolve([]);
  // Checked beside the sorting where the reader waits for it, after it where there is time: what goes needs no check.
  if (sortFirst) await sorting;
  const evidenceFor = evidenceFinder(args.dataset, args.evidence, args.documentIds, args.scope);
  const corrections = new Map<number, string>();
  const waiting = all.flatMap(({ statement }, at) => (leadsIn(statement) || (sortFirst && asides.has(at)) ? [] : [at])).slice(0, MAX_STATEMENTS);
  const worker = async () => {
    for (let at = waiting.shift(); at !== undefined; at = waiting.shift()) {
      const { statement, part } = all[at]!;
      const evidence = evidenceFor(statement, parts[part]!.documentId);
      const reply = await orNothing(
        ask(
          CHECK_SYSTEM,
          `Question asked: ${args.question}\n\n${evidence}\n\nThe statement stands under: ${statement.heading}\nBefore it: ${statement.before}\n\nStatement: ${statement.text}`,
          CHECK_MAX_OUTPUT_TOKENS,
        ),
      );
      const corrected = correctionIn(reply, statement.text, evidence);
      if (corrected !== null) corrections.set(at, corrected);
    }
  };
  await Promise.all([sorting, ...Array.from({ length: Math.min(CONCURRENCY, waiting.length) }, worker)]);
  if (failed) console.warn(`Ask: some statements could not be checked and are kept as written: ${errorMessage(failed)}`);
  const changes = byPart.map(() => new Map<number, string | null>());
  for (const [at, to] of corrections) changes[all[at]!.part]!.set(all[at]!.at, to);
  for (const at of asides) changes[all[at]!.part]!.set(all[at]!.at, null);
  return {
    texts: parts.map((part, at) => withChanges(part.text, byPart[at]!, changes[at]!)),
    done: {
      statements: all.length,
      takenOut: [...asides].sort((left, right) => left - right).map((at) => all[at]!.statement.text),
      corrected: [...corrections].filter(([at]) => !asides.has(at)).map(([at, to]) => ({ from: all[at]!.statement.text, to })),
    },
  };
}

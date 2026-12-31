import { jsonSchema, NoObjectGeneratedError, Output, parsePartialJson, streamText, zodSchema } from "ai";
import { z } from "zod";
import { FINDINGS_CHAR_BUDGET } from "./constants";
import { renderCopies, type CopyFile } from "./copies";
import { errorMessage } from "./errors";
import { FairGate } from "./gate";
import { answerModel, resolveAskModel, resolveReaderModel } from "./model";

/**
 * Read each document on its own, then answer from what every one of them says.
 *
 * A question across many documents - which of them found X, how they compare,
 * how many did Y - fails when one search gathers passages for all of them at
 * once: the documents that rank highest crowd out the rest, and the answer
 * summarises a few of them as if they were all. Here every candidate document
 * is read separately, with its own passages and catalogue card, by parallel
 * calls, and reports what it says on the question or that it says nothing.
 * The agent then writes one answer that has to account for each of them.
 */

/** The most documents one question reads separately. */
export const PER_DOCUMENT_MAX_DOCUMENTS = 64;
/**
 * Calls in flight at once. Each is short - a few thousand tokens in, a few
 * hundred out - so this is what decides how long a question across many
 * documents takes: enough to keep several engines busy, and still a share of
 * what a serving fleet admits at once.
 */
export const PER_DOCUMENT_CONCURRENCY = 16;
/**
 * Calls in flight across every question the console answers at once, unless
 * `FLAKEGRAPH_ASK_READ_SLOTS` says otherwise: below what the engines that serve
 * people run at once, so a call is sent when an engine can start it and its
 * timeout measures the read, not a queue.
 */
export const PER_DOCUMENT_SHARED_SLOTS = 40;
/** Passages each document is read from. */
export const PER_DOCUMENT_PASSAGES = 14;
/** How much of one document's passages and card a call reads. */
export const PER_DOCUMENT_CONTEXT_CHAR_LIMIT = 24_000;
/** Passages each part of a question adds to a document's reading, beyond those for the question as a whole. */
export const PER_DOCUMENT_PASSAGES_PER_ASPECT = 4;
/** A document an exact match chose that came back silent is read again with this much more of it. */
export const REREAD_PASSAGES = 24;
export const REREAD_CONTEXT_CHAR_LIMIT = 30_000;
export const PER_DOCUMENT_MAX_OUTPUT_TOKENS = 3_000;
// Measured from when the reading is sent: under load a reading waits at the engine and writes up to
// sixteen facts, and 90 s cut 40-60% of readings short through a busy gateway.
export const PER_DOCUMENT_CALL_TIMEOUT_MS = 10 * 60_000;
/** A document whose call fails is read once more before it is reported unread. */
export const PER_DOCUMENT_ATTEMPTS = 2;
/**
 * A document with more passages that bear on the question than one reading
 * holds is read in sections - this many readings at most, each of one
 * reading's size - and their findings are merged, so a long document is read
 * where it bears on the question, not only where its best passages are. What
 * it costs follows how much of the document bears on the question, not its
 * length.
 */
export const PER_DOCUMENT_MAX_SECTIONS = 6;
/**
 * Readings of one document at most when the question rests on it and few
 * others: it is then read whole, or as much of it as these hold. The page that
 * answers a question about one report often says so in other words than the
 * question's, and a search that ranks passages by the question leaves it out.
 */
export const PER_DOCUMENT_WHOLE_SECTIONS = 12;
/** Passages a search for a document's sections considers, and the reranker score that counts one as bearing on the question. */
export const SECTION_CANDIDATES = 60;
export const SECTION_MIN_SCORE = 0.5;
const MAX_FACTS = 16;
/** The facts a document's finding is summed up by, and how much of them. */
const SUMMARY_FACTS = 6;
const SUMMARY_CHARACTERS = 1_600;
const MAX_FACT_CHARACTERS = 400;
const MAX_QUOTE_CHARACTERS = 300;
const MAX_ANSWER_CHARACTERS = 900;
const MAX_ISSUES = 5;
/** So few documents bearing on the question are all read further, without choosing among them. */
const MAIN_WITHOUT_CHOOSING = 3;
const MAIN_MAX_OUTPUT_TOKENS = 1_500;
const DECISIVE_MAX_OUTPUT_TOKENS = 400;

export interface DocumentPassage {
  page: number;
  sectionPath: string[];
  text: string;
}

export interface PerDocumentSource {
  documentId: string;
  documentName: string;
  /** The document's catalogue card, when the graph has one. */
  card: string | null;
  /** The folder the document sits in: documents of one folder are usually one study, project or case. */
  group: string | null;
  /** The document's card record on one line - date, who prepared it and for whom, places, sample - when it has one. */
  record?: string | null;
  passages: DocumentPassage[];
  /** How much of the card and passages the reader is shown; PER_DOCUMENT_CONTEXT_CHAR_LIMIT when unset. */
  contextLimit?: number;
  /** Further passages that bear on the question, each list one more reading of the document; see PER_DOCUMENT_MAX_SECTIONS. */
  sections?: DocumentPassage[][];
  /**
   * The further sections, found only once a first reading shows the document's
   * own work is on the question: finding and reading them costs more than the first
   * reading, and a document that says nothing on the question in its best
   * passages rarely says it elsewhere. `whole` asks for all of the document
   * that was not read yet, not only what a search finds.
   */
  moreSections?: (whole: boolean) => Promise<DocumentPassage[][]>;
  /** Which of the document's readings this is, when it is read in sections. */
  part?: { index: number; of: number };
}

/** An assumption of the question that a document contradicts, by stating the opposite. */
export interface PremiseIssue {
  assumption: string;
  verdict: "contradicted";
  why: string;
}

export interface DocumentFinding {
  documentId: string;
  documentName: string;
  group?: string | null;
  /** The document's card record on one line, when it has one. */
  record?: string;
  relevant: boolean;
  /** Bears on the question, but the answer need not rest on it (see mainDocuments). */
  side?: boolean;
  answer: string;
  /** Each fact with the exact words of the document it rests on, the part of the question it bears on, and what kind of statement it is. */
  facts: DocumentFact[];
  /** Statements dropped because a number in them is nowhere in what the reader was given. */
  unverified?: number;
  premiseIssues?: PremiseIssue[];
  /** Why the document could not be read, when it could not. */
  failure?: string;
  /** The reader judged it silent although it listed facts near the question; kept silent, counted for diagnosis. */
  silentWithFacts?: boolean;
  /** Kept from a reading cut off or malformed part way, rather than reported unread. */
  salvaged?: boolean;
  /** The pages whose passages its readings were shown in full, for diagnosis. */
  pagesShown?: number[];
  /** For a document read in sections: how many readings it took, and how many of them failed. */
  sections?: { read: number; failed: number };
  /** The document's other files, when it is filed more than once: read once, as this one, and counted once. */
  copies?: { files: CopyFile[]; differingLines: number };
}

/**
 * What kind of statement a fact is, so an answer does not present one kind as
 * another: a result is what was observed, measured or found; an expectation is
 * what people expect, intend, predict or say they would do; a reaction is how
 * people responded to something shown or tested (a concept, message, profile,
 * design); a conclusion is what the document itself concludes or recommends
 * from its work; cited is what the document reports from another source;
 * method is how the work was done (sample, design, dates).
 */
export const FACT_KINDS = ["result", "expectation", "reaction", "conclusion", "cited", "method", "other"] as const;
export type FactKind = (typeof FACT_KINDS)[number];

export interface DocumentFact {
  statement: string;
  quote: string;
  page: number | null;
  /** The number of the question's aspect it bears on; 0 for the question as a whole. */
  aspect?: number;
  kind?: FactKind;
}

/**
 * What the reader writes, in this order. The facts come first and the verdict
 * last: a model writes a JSON object field by field, and one asked first
 * whether a document bears on the question commits before it has gone through
 * what the document says. Documents holding the answer on their card were
 * judged silent with the verdict first.
 */
const FindingSchema = z.object({
  facts: z
    .array(
      z.object({
        statement: z.string().max(MAX_FACT_CHARACTERS),
        quote: z.string().max(MAX_QUOTE_CHARACTERS),
        page: z.number().int().nullable(),
        aspect: z.number().int().min(0),
        kind: z.enum(FACT_KINDS),
      }),
    )
    .max(MAX_FACTS),
  answer: z.string().max(MAX_ANSWER_CHARACTERS),
  premise_issues: z
    .array(
      z.object({
        assumption: z.string().max(MAX_FACT_CHARACTERS),
        verdict: z.enum(["contradicted"]),
        why: z.string().max(MAX_FACT_CHARACTERS),
      }),
    )
    .max(MAX_ISSUES),
  relevant: z.boolean(),
});

/** A reading as the reader wrote it, cut to the schema's bounds. */
export interface ReaderOutput {
  facts: Array<Required<DocumentFact>>;
  answer: string;
  premiseIssues: PremiseIssue[];
  /** The reader's own verdict, null when it gave none. */
  relevant: boolean | null;
}

/** Text cut to a limit at a word, marked as cut. */
function clip(text: string, limit: number): string {
  const trimmed = text.trim();
  if (trimmed.length <= limit) return trimmed;
  const cut = trimmed.slice(0, limit - 1);
  const space = cut.lastIndexOf(" ");
  return `${(space > limit / 2 ? cut.slice(0, space) : cut).trimEnd()}…`;
}

const SENTENCE_BREAK = /(?<=[.!?])\s+(?=[A-Z"'(])/;

/** An answer cut to a limit at a sentence, so what is kept reads whole. */
function clipSentences(text: string, limit: number): string {
  const sentences = text.trim().split(SENTENCE_BREAK);
  let kept = "";
  for (const sentence of sentences) {
    const next = kept ? `${kept} ${sentence}` : sentence;
    if (next.length > limit) break;
    kept = next;
  }
  return kept || clip(sentences[0] ?? "", limit);
}

function pageOf(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return Math.trunc(value);
  const digits = typeof value === "string" ? /\d+/.exec(value)?.[0] : undefined;
  return digits ? Number.parseInt(digits, 10) : null;
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  Boolean(value) && typeof value === "object" && !Array.isArray(value);

/**
 * A reading read leniently: what is over a bound is cut to it, a fact or an
 * issue that is malformed is left out, a kind the schema does not know is
 * "other". The bounds guide the reader, but checking them strictly failed the
 * whole reading - an answer a little over its limit lost every fact with it -
 * and it was the documents with the most to say that went unread that way.
 * A reading cut off part way (`cutOff`) also loses the fact and the sentence
 * it was writing, which may be incomplete. Null when it is not an object.
 */
export function readerOutput(value: unknown, options: { cutOff?: boolean } = {}): ReaderOutput | null {
  if (!isRecord(value)) return null;
  const written = Array.isArray(value.facts) ? value.facts : [];
  // kind is a fact's last field: a cut-off fact without it may end mid-statement.
  const last = written.at(-1);
  const whole = options.cutOff && !(isRecord(last) && typeof last.kind === "string") ? written.slice(0, -1) : written;
  const facts = whole
    .filter(isRecord)
    .filter((fact) => typeof fact.statement === "string" && fact.statement.trim())
    .slice(0, MAX_FACTS)
    .map((fact) => ({
      statement: clip(fact.statement as string, MAX_FACT_CHARACTERS),
      quote: typeof fact.quote === "string" ? clip(fact.quote, MAX_QUOTE_CHARACTERS) : "",
      page: pageOf(fact.page),
      aspect: typeof fact.aspect === "number" && Number.isInteger(fact.aspect) && fact.aspect > 0 ? fact.aspect : 0,
      kind: (FACT_KINDS as readonly unknown[]).includes(fact.kind) ? (fact.kind as FactKind) : "other",
    }));
  let answer = typeof value.answer === "string" ? value.answer.trim() : "";
  if (options.cutOff && answer && !/[.!?"')\]]$/.test(answer)) {
    // The sentence being written when the output stopped.
    answer = answer.split(SENTENCE_BREAK).slice(0, -1).join(" ");
  }
  const premiseIssues = (Array.isArray(value.premise_issues) ? value.premise_issues : [])
    .filter(isRecord)
    .filter(
      (issue) =>
        typeof issue.assumption === "string" &&
        issue.assumption.trim() !== "" &&
        issue.verdict === "contradicted",
    )
    .slice(0, MAX_ISSUES)
    .map((issue) => ({
      assumption: clip(issue.assumption as string, MAX_FACT_CHARACTERS),
      verdict: issue.verdict as PremiseIssue["verdict"],
      why: typeof issue.why === "string" ? clip(issue.why, MAX_FACT_CHARACTERS) : "",
    }));
  return {
    facts,
    answer: answer ? clipSentences(answer, MAX_ANSWER_CHARACTERS) : "",
    premiseIssues,
    relevant: typeof value.relevant === "boolean" ? value.relevant : null,
  };
}

/** The schema the reader is shown, checked leniently (see readerOutput). */
const READER_OUTPUT = jsonSchema<ReaderOutput>(() => zodSchema(FindingSchema).jsonSchema, {
  validate: (value) => {
    const output = readerOutput(value);
    return output ? { success: true, value: output } : { success: false, error: new Error("the reading is not a JSON object") };
  },
});

/**
 * What a reading that could not be parsed still holds - the facts it had
 * written when it stopped at its output limit or broke off - so a long
 * reading of a rich document is kept in part rather than lost. Null when
 * nothing is left.
 */
export async function salvageReading(text: string | undefined): Promise<ReaderOutput | null> {
  const start = text ? text.indexOf("{") : -1;
  if (!text || start < 0) return null;
  const parsed = await parsePartialJson(text.slice(start).replace(/\s*```\s*$/, ""));
  if (parsed.state !== "successful-parse" && parsed.state !== "repaired-parse") return null;
  const output = readerOutput(parsed.value, { cutOff: parsed.state === "repaired-parse" });
  return output && (output.facts.length || output.answer) ? output : null;
}

const SYSTEM = `You read one document for one question and report everything that document states that bears on it, so that an answer drawing on many documents misses nothing this one says.

The question is the asker's own words, and may be followed by the agent's focus for each document. Its rules - what counts, what is included or left out, which dates, places, groups or kinds of document - apply exactly as the asker worded them, never tighter and never looser. Where that focus restates one of them otherwise, the asker's words decide.

The input may list the question's parts as numbered aspects; a document often bears on only some of them. Write the facts first, then the answer, then the premise issues, and decide relevant last, from the facts you found.
- facts are every statement of the document that bears on any aspect, up to sixteen, the most decisive first. A statement bears on an aspect when it speaks to it even in part - for one of the places, groups, products, times or sides it asks about; when unsure, list it. What fell short - confused, failed, was rejected or held back - bears on it as much as what worked. An aspect across documents - which of them did something, how many, how they compare, which is most common or most often named - is answered by putting each document's part together, so no one document answers it whole: a document bears on it when it states its own part, the thing the answer would list, count or compare - who prepared it and for whom, where and when, what it tested, what it found. Each fact has:
  statement - the fact in one sentence, with its number, unit, the group or base a number is of, the place and the time; never round, convert, add up or combine numbers, and give each number the document states on the question as a fact of its own. A number labelled with another group, place or time - a comparison such as "vs. US 42%" or "▲2021: 30%" - is that one's, not the document's own, and it compares with a number of the document's own only where the text joins the two, in one sentence or table row: a label on a line of its own, as a slide's loose text leaves it, is reported alone, never paired with a number near it. Keep what limits the fact: the country, product, study, group, chart or stage its heading, box or sentence gives it to, and whether the document calls it a scenario, a proposal, an example, illustrative or of an earlier date. Where the passage names none, the statement names none - never the question's;
  quote - the exact words of the passage or card it rests on, copied, not paraphrased, holding every number of the statement;
  page - the page it is on, null when not given;
  aspect - the number of the aspect it bears on, 0 when it bears on the question as a whole;
  kind - result (what was observed, measured or found), expectation (what people expect, intend, predict or say they would do), reaction (how people responded to something they were shown or that was tested - a concept, message, profile or design; what such a thing itself says or claims is part of it, never a result), conclusion (what the document itself concludes or recommends from its work - implications, advice, next steps), cited (what the document reports from another source), method (how the work was done: sample, design, dates), or other.
- answer is what this document says on the question, in up to five sentences, keeping its numbers, units, dates, places, sample sizes and qualifiers exactly as written. Report only what it states: never what it does not mention, state or cover - a gap is not a finding, in the answer or as a fact. A statement the document itself makes - that a sample excluded a group, that a market was not surveyed - is a finding. Keep the document's own framing, never the question's: what holds people back from starting, extending or adopting something is not a reason they stop it, a preference for an alternative is not a switch away, and a change it reports without a reason has none.
- premise_issues: the question may take things for granted (listed as assumptions). For each assumption about what this document itself reports - its own study, sample, places, dates or results - that the document contradicts, by stating the opposite, say why in one sentence. Leave it empty when the document agrees, does not mention it, or does not concern it: not stating something is no contradiction. Leave out assumptions about other documents or the collection - that studies on a subject exist, how many there are, what a set of them covers: one document cannot contradict those, and being a single study is no contradiction.
- relevant is true when any fact you listed bears on the question. It is false only when the document states nothing on any aspect, and then facts and answer are empty.
- Use only the document's name, folder, card and passages given; its name and folder are part of what it states. Never use outside knowledge, never spell out an abbreviation the text does not, and never infer what the document does not say: an organization, product, place or claim the question names is in it only where its own words state it.`;

const FULL_ANSWER = `Write a full answer, not a summary of one: for each part of the question, in its own section, every point the first documents above make on it - what each concludes or recommends, what it found for each group, place, product or time it distinguishes, and what speaks against - each point in one or two sentences with its numbers and the documents behind it. Put together what several say; leave out what does not answer the question. Begin with two or three sentences that answer it as a whole from what the documents show. What documents report of opinions, practice, associations or recommendations is evidence on the question: never open with, or dwell on, what they did not test or compare directly.`;

const MAIN_SYSTEM = `Documents were read one by one for a question, each on its own. From what the readers found, choose the documents to read further for it: those the answer should rest on.

For each numbered part of the question, or the question as a whole when it has none, list the numbers of every document whose own findings answer it, even in part: one whose study covers only some of the groups, places, products or times the question compares, or one finding of a broader study, answers its part, and the answer needs every one of them. When in doubt, list it. Leave out only a document that merely mentions it, gives background, or whose findings are about another product, group, place or time than the question's.`;

const DECISIVE_SYSTEM = `One document was read in parts for a question, and each part's facts are listed. List the numbers of the facts that answer the question, the most decisive first, ${SUMMARY_FACTS * 2} at most.

A fact answers it when it states what is asked for: for the very thing, group, place and time the question names. When the question asks what a document concludes or recommends, that is where the document says so, not the findings beside it. Leave out what is only near the question, what repeats a fact already listed, and what describes the document itself. When two facts give different numbers for the same thing, list both.`;

const DecisiveSchema = z.object({ facts: z.array(z.number().int()) });

const MainDocumentsSchema = z.object({ parts: z.array(z.object({ part: z.number().int(), documents: z.array(z.number().int()) })) });

/**
 * A sentence that reports what the document leaves out - "The document does not
 * state ..." - rather than something it says. A reader asked to report only
 * what a document states still writes these; they read as findings and lead the
 * answer to deny what other documents show. A statement the document makes
 * about its own scope ("the study did not include beekeepers") is kept.
 */
const GAP_VERBS =
  "(?:explicitly |specifically |directly )?(?:state|say|mention|specify|report|cover|provide|discuss|address|describe|indicate|identify|give|detail|contain|present|list|explain|name|quantify|clarify|reference|break down|offer|compare|analy[sz]e|assess|measure|examine|evaluate|show|establish|study|investigate|explore|focus on|look at)\\b";
const GAP_SUBJECT = "(?:(?:the|this) (?:[\\w-]+ )?(?:document|report|presentation|deck|text|source|card|passage)s?|it)";
// What a document holds none of: "it reports no head-to-head data".
const GAP_NONE =
  "(?:gives|reports|provides|states|offers|contains|includes|presents|shows|has) no (?:[\\w-]+ ){0,4}?(?:data|numbers|figures|findings|information|details|comparisons?|breakdown)\\b";
// What one document cannot settle on its own - how it compares with others,
// whether they agree - is the answer's to put together, not a finding of it.
const GAP_CLAUSE = `${GAP_SUBJECT} (?:also )?(?:(?:does not|doesn't|do not|did not|never) ${GAP_VERBS}|${GAP_NONE}|(?:cannot|can't) (?:be )?(?:say|tell|said|told|answer|assess|determine|establish|confirm|compare)\\w*)`;
const GAP_SENTENCE = new RegExp(`^${GAP_CLAUSE}`, "i");
/** Where a sentence that states something goes on to say what the document leaves out. */
const TRAILING_GAP = new RegExp(`\\s*[,;]\\s+(?:(?:so|and|but|while)\\s+)?(?=${GAP_CLAUSE})`, "i");
const NO_INFORMATION_SENTENCE =
  /^(?:(?:there (?:is|are) )?no (?:information|data|details|mention|figures|numbers) (?:is |are )?(?:given|provided|reported|stated|available|on|about|of|for)\b|no (?:[\w-]+ ){0,4}?(?:data|numbers|figures|findings|information|details|comparisons?|breakdown)\b.*\b(?:is|are|was|were) (?:given|provided|reported|stated|shown|presented|mentioned|made|available)(?: (?:in|by) (?:the|this) [\w-]+)?\.?$)/i;

/**
 * The numbers a text states, as compared: digits only, so "1,001", "1.001" and
 * "1001" are one number. Single digits are left out - they are counts and list
 * numbers too common to check.
 */
export function numbersIn(text: string): Set<string> {
  const found = new Set<string>();
  for (const match of text.matchAll(/\d[\d.,\u202f\u00a0]*\d|\d/g)) {
    const digits = match[0].replace(/[^\d]/g, "");
    if (digits.length >= 2) found.add(digits.replace(/^0+(?=\d)/, ""));
  }
  return found;
}

/** A reader's answer without the sentences holding a number the document never states. */
export function verifyNumbers(answer: string, known: ReadonlySet<string>): { text: string; dropped: number } {
  if (!answer.trim()) return { text: "", dropped: 0 };
  const sentences = answer.trim().split(SENTENCE_BREAK);
  const kept = sentences.filter((sentence) => [...numbersIn(sentence)].every((number) => known.has(number)));
  return { text: kept.join(" ").trim(), dropped: sentences.length - kept.length };
}

/** The words of a text as compared: letters and digits in lower case; writing without spaces counts by the character. */
function wordsIn(text: string): string[] {
  return text.normalize("NFKC").toLowerCase().match(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Thai}]|[\p{L}\p{N}]+/gu) ?? [];
}

const OTHER_SCRIPT = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}\p{Script=Thai}\p{Script=Arabic}\p{Script=Cyrillic}]/gu;

/** Whether a text holds characters of a script its source does not: a model that slips into another language mid-sentence. */
export function strayScript(text: string, source: string): boolean {
  const found = text.match(OTHER_SCRIPT);
  if (!found) return false;
  const known = new Set(source.match(OTHER_SCRIPT) ?? []);
  return found.some((character) => !known.has(character));
}

/** A summary of fewer than three words says nothing: a stray label or mark where one should be. */
function saysSomething(answer: string): boolean {
  return (answer.match(/[\p{L}\p{N}]+/gu) ?? []).length >= 3 || strayScript(answer, "");
}

/** The share of a quote's words, and of its runs of three words, the document must hold: a quote may join two lines or mend a typo, not say something else. */
const QUOTE_MIN_SHARE = 0.5;
const QUOTE_RUN = 3;

/** A text's words and its runs of words, as quotes are compared with them. */
export function statedWords(text: string): ReadonlySet<string> {
  const words = wordsIn(text);
  return new Set([...words, ...runsOf(words)]);
}

function runsOf(words: readonly string[]): string[] {
  return words.slice(QUOTE_RUN - 1).map((_, index) => words.slice(index, index + QUOTE_RUN).join(" "));
}

/** The first facts found, as sentences: without one that gives the same numbers from the same page as an earlier one. */
export function firstFacts(facts: ReadonlyArray<{ statement: string; page: number | null }>): string {
  const seen = new Set<string>();
  const lines: string[] = [];
  let used = 0;
  for (const { statement, page } of facts) {
    const numbers = [...numbersIn(statement)].sort().join(" ");
    const key = numbers ? `${page} ${numbers}` : statement.toLowerCase();
    const line = /[.!?]["')\]]*$/.test(statement) ? statement : `${statement}.`;
    if (seen.has(key) || (lines.length > 0 && used + line.length > SUMMARY_CHARACTERS)) continue;
    seen.add(key);
    lines.push(line);
    used += line.length + 1;
    if (lines.length === SUMMARY_FACTS) break;
  }
  return lines.join(" ");
}

/** Whether a quote's words are the document's; a quote of fewer than three words says too little to tell. */
export function quoteStated(quote: string, known: ReadonlySet<string>): boolean {
  const words = wordsIn(quote);
  const runs = runsOf(words);
  return (
    runs.length === 0 ||
    (words.filter((word) => known.has(word)).length >= words.length * QUOTE_MIN_SHARE &&
      runs.filter((run) => known.has(run)).length >= runs.length * QUOTE_MIN_SHARE)
  );
}

/**
 * A statement without the long forms its source does not give: a reader spells
 * out an abbreviation from what it knows or guesses, "QRS (Quick Response Scheme)" or
 * "Quick Response Scheme (QRS)", and the guess reads as the document's.
 */
export function withoutGuessedForms(statement: string, source: string): string {
  const said = ` ${wordsIn(source).join(" ")} `;
  const stated = (text: string) => said.includes(` ${wordsIn(text).join(" ")} `);
  const spells = (form: string, short: string) => {
    const initials = wordsIn(form).map((word) => word[0]).join("");
    const letters = wordsIn(short).join("");
    return wordsIn(form).length > 1 && initials[0] === letters[0] && [...letters].filter((letter) => initials.includes(letter)).length >= letters.length * 0.6;
  };
  return statement
    .replace(/(?<![\p{L}\p{N}])(\p{Lu}[\p{Lu}\p{N}&/-]{1,7})s? \(([^()\d]{5,80})\)/gu, (whole, short: string, form: string) =>
      spells(form, short) && !stated(form) ? short : whole,
    )
    .replace(/((?:[\p{L}'’-]+ ){1,7}[\p{L}'’-]+) \((\p{Lu}[\p{Lu}\p{N}&/-]{1,7})s?\)/gu, (whole, before: string, short: string) => {
      const words = before.split(" ");
      // The long form is the nearest of the words before it that spell it.
      const start = words.findLastIndex((_, index) => words.length - index <= short.length + 2 && spells(words.slice(index).join(" "), short));
      if (start < 0) return whole;
      const form = words.slice(start).join(" ");
      return stated(form) ? whole : [...words.slice(0, start), short].join(" ");
    });
}

/** A document's reading cut to half its passages and context, for a second try after a failed one. */
export function smallerSource(source: PerDocumentSource): PerDocumentSource {
  const limit = source.contextLimit ?? PER_DOCUMENT_CONTEXT_CHAR_LIMIT;
  return {
    ...source,
    passages: source.passages.slice(0, Math.max(1, Math.ceil(source.passages.length / 2))),
    contextLimit: Math.floor(limit / 2),
  };
}

/** Whether a sentence only reports what the document leaves out. */
function isGap(sentence: string): boolean {
  const text = sentence.trim();
  // "It does not state X, but reports Y" still carries a finding.
  return (GAP_SENTENCE.test(text) || NO_INFORMATION_SENTENCE.test(text)) && !/\b(?:but|however|instead|although|while)\b/i.test(text);
}

/** The answer without the sentences that only report what the document leaves out. */
export function withoutGaps(answer: string): string {
  return answer
    .trim()
    .split(SENTENCE_BREAK)
    .map(withoutLeadingGap)
    .filter((sentence) => sentence && !isGap(sentence))
    .map(withoutTrailingGap)
    .filter(Boolean)
    .join(" ")
    .trim();
}

/** A sentence without an opening clause that only says what the document leaves out: "It does not study X; it reports Y." */
function withoutLeadingGap(sentence: string): string {
  const cut = sentence.indexOf("; ");
  if (cut < 0 || !isGap(sentence.slice(0, cut))) return sentence;
  const rest = sentence.slice(cut + 2);
  return withoutLeadingGap(rest.charAt(0).toUpperCase() + rest.slice(1));
}

/** A few words that only open a sentence: "However", "For the north". */
const OPENING_ONLY =
  /^(?:however|therefore|thus|also|additionally|for|in|on|at|as|by|from|with|within|regarding|concerning|beyond|apart|while|although|though|since|given)\b/i;
const OPENING_MAX_WORDS = 6;

/** A sentence without a closing clause that only says what the document leaves out. */
function withoutTrailingGap(sentence: string): string {
  const match = TRAILING_GAP.exec(sentence);
  if (!match || match.index === 0) return sentence;
  const tail = sentence.slice(match.index + match[0].length);
  if (!isGap(tail)) return sentence;
  const head = sentence.slice(0, match.index).replace(/[.!?]$/, "");
  // "However, it does not state X" and "For the north, it does not state X" leave an opening that says nothing alone.
  return OPENING_ONLY.test(head) && !/\d/.test(head) && wordsIn(head).length <= OPENING_MAX_WORDS ? "" : `${head}.`;
}

/** Render one document's card and passages within the context bound. */
export function documentContext(source: PerDocumentSource, limit = PER_DOCUMENT_CONTEXT_CHAR_LIMIT): string {
  return shownInContext(source, limit).text;
}

/** How many of a source's passages its reading is shown in full; the next one may be cut and the rest are not shown. */
export function passagesShown(source: PerDocumentSource, limit = source.contextLimit ?? PER_DOCUMENT_CONTEXT_CHAR_LIMIT): number {
  return shownInContext(source, limit).shown;
}

const CARD_FINDINGS = /^Key findings:/m;

function shownInContext(source: PerDocumentSource, limit: number): { text: string; shown: number } {
  // The folder is the collection's statement about the document - often its
  // study, agency or date - and costs one line.
  const parts: string[] = [`Document: ${source.documentName}${source.group ? `\nFolder: ${source.group}` : ""}`];
  if (source.part) {
    parts.push(
      `This is reading ${source.part.index} of ${source.part.of} of this document: each holds other passages of it that bear on the question. Report what these passages state; the other readings cover the rest.`,
    );
  }
  // The card's findings are a model's summary of the document, not its words:
  // shown here, one of them that is wrong is quoted as if a page said it.
  const card = source.card?.split(CARD_FINDINGS)[0]?.trim();
  if (card) {
    parts.push(`Card:\n${card}`);
  }
  let used = parts.join("\n\n").length;
  let shown = 0;
  for (const passage of source.passages) {
    const heading = passage.sectionPath.length ? ` ${passage.sectionPath.join(" > ")}` : "";
    const block = `[p${passage.page}]${heading}\n${passage.text}`;
    if (used + block.length + 2 > limit) {
      const room = limit - used - 2;
      if (room > 200) {
        parts.push(`${block.slice(0, room)} …`);
      }
      break;
    }
    parts.push(block);
    used += block.length + 2;
    shown += 1;
  }
  return { text: parts.join("\n\n"), shown };
}

/**
 * Read every source for the question, in parallel, and return their findings
 * in the order given. A document whose call fails is reported as unread
 * rather than left out, so the answer can say it could not check it. A source
 * still being gathered is read as soon as it is ready, not when every one is.
 */
export async function readEachDocument(
  question: string,
  pending: ReadonlyArray<PerDocumentSource | Promise<PerDocumentSource>>,
  options: {
    concurrency?: number;
    signal?: AbortSignal;
    onProgress?: (done: number, total: number) => void;
    /** What the question takes for granted, checked against each document. */
    assumptions?: readonly string[];
    /** The question's parts, numbered, that each document's facts are tied to. */
    aspects?: readonly string[];
    /** Documents the question points at: read whole when they bear on it. */
    named?: ReadonlySet<string>;
  } = {},
): Promise<DocumentFinding[]> {
  // Each is awaited in turn below; one failing first must not leave the others' failures unhandled.
  for (const source of pending) if (source instanceof Promise) source.catch(() => undefined);
  const model = resolveReaderModel();
  if (!model) {
    throw new Error("Reading documents one by one needs the console's model.");
  }
  const sources: PerDocumentSource[] = new Array(pending.length);
  const results: DocumentFinding[] = new Array(pending.length);
  const gate = sharedGate();
  const tenant = Symbol(question);
  const each = async (task: (index: number) => Promise<void>): Promise<void> => {
    let next = 0;
    const worker = async () => {
      while (next < pending.length) {
        await task(next++);
      }
    };
    const width = Math.max(1, Math.min(options.concurrency ?? PER_DOCUMENT_CONCURRENCY, pending.length));
    await Promise.all(Array.from({ length: width }, worker));
  };
  const read = async (part: PerDocumentSource): Promise<DocumentFinding> => {
    let finding: DocumentFinding;
    let attempts = 0;
    do {
      // A reading that failed - cut off, timed out, unparseable - is tried
      // again on less of the document, so a large one is read in part rather
      // than not at all.
      const attempt = attempts === 0 ? part : smallerSource(part);
      const release = await gate.acquire(tenant, options.signal);
      try {
        finding = await readOne(question, attempt, model, options.signal, options.assumptions ?? [], options.aspects ?? []);
      } finally {
        release();
      }
      options.signal?.throwIfAborted();
      attempts += 1;
    } while (finding.failure && attempts < PER_DOCUMENT_ATTEMPTS);
    return finding;
  };
  let done = 0;
  await each(async (index) => {
    const source = (sources[index] = await pending[index]!);
    // A document's sections are read side by side, each through the shared slots.
    results[index] = mergeFindings(await Promise.all(sectionSources(source).map(read)));
    done += 1;
    options.onProgress?.(done, pending.length);
  });
  const main = await mainDocuments(question, results, options.signal, options.aspects ?? []);
  await each(async (index) => {
    const source = sources[index]!;
    const finding = results[index]!;
    let found: DocumentFinding = main && finding.relevant && !main.has(index) ? { ...finding, side: true } : finding;
    // What the answer rests on is read further.
    if (main?.has(index) && source.moreSections) {
      const whole = main.size <= MAIN_WITHOUT_CHOOSING || Boolean(options.named?.has(source.documentId));
      const sections = await source.moreSections(whole);
      const further = sectionSources({ ...source, sections }, whole ? PER_DOCUMENT_WHOLE_SECTIONS : PER_DOCUMENT_MAX_SECTIONS).slice(1);
      if (further.length) {
        const merged = mergeFindings([finding, ...(await Promise.all(further.map(read)))]);
        found = await decisiveFirst(question, merged, options.signal);
      }
    }
    results[index] = found;
  });
  return results;
}

/**
 * The documents the answer should rest on, by their place in the findings,
 * chosen by one call that sees what the first reading of every document found.
 * A reader asked whether its own document is one cannot compare: it calls a
 * study of one market beside the point of a question comparing three. Null,
 * every document counting the same and none read further, when there are too
 * few to choose from, or the call fails or chooses none.
 */
async function mainDocuments(
  question: string,
  findings: readonly DocumentFinding[],
  signal: AbortSignal | undefined,
  aspects: readonly string[],
): Promise<ReadonlySet<number> | null> {
  const bearing = findings.flatMap((finding, index) => (finding.relevant ? [index] : []));
  if (bearing.length <= MAIN_WITHOUT_CHOOSING) {
    return new Set(bearing);
  }
  const model = resolveAskModel();
  if (!model) {
    return null;
  }
  const timeout = AbortSignal.timeout(PER_DOCUMENT_CALL_TIMEOUT_MS);
  const listed = bearing.map((place, number) => {
    const { documentName, record, answer } = findings[place]!;
    return [`[${number + 1}] ${documentName}`, ...(record ? [`Record: ${record}`] : []), answer].join("\n");
  });
  const streamed = streamedCall();
  try {
    const result = streamText({
      model: answerModel(model),
      output: Output.object({ schema: MainDocumentsSchema }),
      ...model.structuredOptions,
      temperature: 0,
      maxOutputTokens: MAIN_MAX_OUTPUT_TOKENS,
      abortSignal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      instructions: MAIN_SYSTEM,
      prompt: [
        `Question: ${question}`,
        aspects.length > 1 ? `Parts: ${aspects.map((item, index) => `${index + 1}. ${item}`).join("; ")}` : "",
        ...listed,
      ]
        .filter(Boolean)
        .join("\n\n"),
      onError: streamed.onError,
    });
    const output = await streamed.output(result);
    const chosen = new Set((output?.parts ?? []).flatMap((part) => part.documents.flatMap((number) => bearing[number - 1] ?? [])));
    return chosen.size ? chosen : null;
  } catch (error) {
    signal?.throwIfAborted();
    console.warn(`Ask: the documents to read further could not be chosen, and each is kept as first read: ${errorMessage(error)}`);
    return null;
  }
}

/**
 * A document's facts from several readings, those that answer the question
 * first. Each reading saw one part of the document and put its own part's
 * facts first, so only a look at all of them can tell the page that answers
 * the question from the pages near it. The facts chosen sum the document up;
 * the others follow them. As merged when there is little to choose from, or
 * the call fails or chooses none.
 */
async function decisiveFirst(question: string, finding: DocumentFinding, signal: AbortSignal | undefined): Promise<DocumentFinding> {
  const model = resolveReaderModel();
  if (!model || !finding.relevant || finding.facts.length <= SUMMARY_FACTS) {
    return finding;
  }
  const timeout = AbortSignal.timeout(PER_DOCUMENT_CALL_TIMEOUT_MS);
  const streamed = streamedCall();
  const release = await sharedGate().acquire(Symbol(finding.documentName), signal);
  try {
    const result = streamText({
      model: model.languageModel,
      output: Output.object({ schema: DecisiveSchema }),
      ...model.structuredOptions,
      temperature: 0,
      maxOutputTokens: DECISIVE_MAX_OUTPUT_TOKENS,
      abortSignal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      instructions: DECISIVE_SYSTEM,
      prompt: [
        `Question: ${question}`,
        `Document: ${finding.documentName}`,
        finding.facts.map((fact, index) => `[${index + 1}]${fact.page != null ? ` p${fact.page}:` : ""} ${fact.statement}`).join("\n"),
      ].join("\n\n"),
      onError: streamed.onError,
    });
    const output = await streamed.output(result);
    const chosen = [...new Set(output?.facts ?? [])].flatMap((number) => finding.facts[number - 1] ?? []);
    if (!chosen.length) return finding;
    const first = new Set(chosen);
    return { ...finding, facts: [...chosen, ...finding.facts.filter((fact) => !first.has(fact))], answer: firstFacts(chosen) };
  } catch (error) {
    signal?.throwIfAborted();
    console.warn(`Ask: a document's facts could not be ordered, and stay as read: ${errorMessage(error)}`);
    return finding;
  } finally {
    release();
  }
}

/**
 * The readings of a document: itself, or, when it has sections, one reading per
 * section, the first with the card and its best passages and the others
 * without the card, each marked with its place.
 */
export function sectionSources(source: PerDocumentSource, most = PER_DOCUMENT_MAX_SECTIONS): PerDocumentSource[] {
  const sections = (source.sections ?? []).filter((passages) => passages.length > 0).slice(0, most - 1);
  if (sections.length === 0) {
    return [source];
  }
  const of = sections.length + 1;
  const { sections: _sections, ...first } = source;
  return [
    { ...first, part: { index: 1, of } },
    ...sections.map((passages, at) => ({ ...first, card: null, passages, part: { index: at + 2, of } })),
  ];
}

/**
 * One document's finding from the findings of its readings: the facts any of
 * them found, without repeats, under the first bearing reading's answer. A
 * reading of one section sees only part of the document, so its answer's
 * claims about the rest - "the report does not cover X" - would contradict
 * what another section found; the facts, each with its quote, stand for it.
 */
export function mergeFindings(findings: DocumentFinding[]): DocumentFinding {
  if (findings.length === 1) {
    return findings[0]!;
  }
  const read = findings.filter((finding) => !finding.failure);
  const failed = findings.length - read.length;
  if (read.length === 0) {
    return { ...findings[0]!, sections: { read: findings.length, failed } };
  }
  const bearing = read.filter((finding) => finding.relevant);
  const seenFacts = new Set<string>();
  // Taken in turn from each reading, whose most decisive come first, so a section's main facts stand before another's lesser ones.
  const facts = Array.from({ length: Math.max(0, ...bearing.map((finding) => finding.facts.length)) }, (_, rank) => bearing.flatMap((finding) => finding.facts[rank] ?? []))
    .flat()
    .filter((fact) => {
      const key = `${fact.statement.trim().toLowerCase()}\u0000${fact.quote.trim().toLowerCase()}`;
      return !seenFacts.has(key) && Boolean(seenFacts.add(key));
    });
  const seenIssues = new Set<string>();
  const premiseIssues = read
    .flatMap((finding) => finding.premiseIssues ?? [])
    .filter((issue) => {
      const key = `${issue.verdict}\u0000${issue.assumption.trim().toLowerCase()}`;
      return !seenIssues.has(key) && Boolean(seenIssues.add(key));
    });
  const unverified = read.reduce((sum, finding) => sum + (finding.unverified ?? 0), 0);
  const { failure: _failure, silentWithFacts: _silentWithFacts, salvaged: _salvaged, unverified: _unverified, ...base } = read[0]!;
  return {
    ...base,
    relevant: bearing.length > 0,
    answer: facts.length ? firstFacts(facts) : (bearing[0]?.answer ?? ""),
    facts,
    premiseIssues,
    ...(unverified ? { unverified } : {}),
    ...(bearing.length === 0 && read.some((finding) => finding.silentWithFacts) ? { silentWithFacts: true } : {}),
    ...(read.some((finding) => finding.salvaged) ? { salvaged: true } : {}),
    pagesShown: pagesOf(read.flatMap((finding) => finding.pagesShown ?? [])),
    sections: { read: findings.length, failed },
  };
}

function pagesOf(pages: number[]): number[] {
  return [...new Set(pages)].sort((a, b) => a - b);
}

let gate: FairGate | null = null;

/** The one gate every question's reads share. */
export function sharedGate(): FairGate {
  if (!gate) {
    const configured = Number.parseInt(process.env.FLAKEGRAPH_ASK_READ_SLOTS ?? "", 10);
    gate = new FairGate(Number.isFinite(configured) && configured > 0 ? configured : PER_DOCUMENT_SHARED_SLOTS);
  }
  return gate;
}

/**
 * A structured call streamed, though its object is used whole. A model that
 * thinks before it writes sends nothing meanwhile, for minutes on a long
 * document, and the runtime's fetch gives up on a response silent for 300 s -
 * before the call's own time limit. Its object comes whole, or as the error
 * it failed with: cut off, the reply it wrote; broken, the stream's own error.
 */
function streamedCall() {
  let failed: unknown;
  return {
    onError: ({ error }: { error: unknown }) => {
      failed ??= error;
    },
    output: async <T>(result: { output: PromiseLike<T> }): Promise<T> => {
      try {
        return await result.output;
      } catch (error) {
        throw NoObjectGeneratedError.isInstance(error) ? error : (failed ?? error);
      }
    },
  };
}

async function readOne(
  question: string,
  source: PerDocumentSource,
  model: NonNullable<ReturnType<typeof resolveReaderModel>>,
  signal: AbortSignal | undefined,
  assumptions: readonly string[],
  aspects: readonly string[] = [],
): Promise<DocumentFinding> {
  const base = {
    documentId: source.documentId,
    documentName: source.documentName,
    group: source.group,
    ...(source.record ? { record: source.record } : {}),
  };
  if (!source.card && source.passages.length === 0) {
    return { ...base, relevant: false, answer: "", facts: [] };
  }
  const timeout = AbortSignal.timeout(PER_DOCUMENT_CALL_TIMEOUT_MS);
  const { text: context, shown } = shownInContext(source, source.contextLimit ?? PER_DOCUMENT_CONTEXT_CHAR_LIMIT);
  const streamed = streamedCall();
  let output: ReaderOutput | null;
  let salvaged = false;
  try {
    const result = streamText({
      model: model.languageModel,
      output: Output.object({ schema: READER_OUTPUT }),
      ...model.structuredOptions,
      temperature: 0,
      maxOutputTokens: PER_DOCUMENT_MAX_OUTPUT_TOKENS,
      abortSignal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      instructions: SYSTEM,
      prompt: [
        `Question: ${question}`,
        aspects.length ? `Aspects of the question:\n${aspects.map((item, index) => `${index + 1}. ${item}`).join("\n")}` : "",
        assumptions.length ? `Assumptions of the question:\n${assumptions.map((item) => `- ${item}`).join("\n")}` : "",
        context,
      ]
        .filter(Boolean)
        .join("\n\n"),
      onError: streamed.onError,
    });
    output = await streamed.output(result);
  } catch (error) {
    // A reading that broke off - at its output limit, or malformed at the end -
    // still holds the facts it wrote first.
    output = NoObjectGeneratedError.isInstance(error) ? await salvageReading(error.text) : null;
    if (!output) {
      return { ...base, relevant: false, answer: "", facts: [], failure: errorMessage(error) };
    }
    salvaged = true;
  }
  if (!output) {
    return { ...base, relevant: false, answer: "", facts: [], failure: "the model returned nothing" };
  }
  // A number the document never states is the reader's, not the document's:
  // the sentence or fact holding it is dropped. So is a fact that only says
  // what the document leaves out.
  const known = numbersIn(context);
  const knownWords = statedWords(context);
  // Facts whose quotes are not the document's words are not from it. When
  // every quoted fact is such, neither is the answer: the reading is of
  // something else, and is tried again like any that failed.
  const quoted = output.facts.filter((fact) => fact.quote.trim().length > 0);
  if (quoted.length > 0 && quoted.every((fact) => !quoteStated(fact.quote, knownWords))) {
    return { ...base, relevant: false, answer: "", facts: [], failure: "the reading quotes nothing the document says" };
  }
  // A slip into another script is the model's, not the document's.
  const own = (text: string) => !strayScript(text, `${question}\n${context}`);
  const summary = verifyNumbers(withoutGaps(output.answer), known);
  const stated = output.facts
    .map((fact) => ({ ...fact, statement: withoutGuessedForms(withoutGaps(fact.statement), context) }))
    .filter((fact) => fact.statement.length > 0);
  const facts = stated.filter(
    (fact) =>
      quoteStated(fact.quote, knownWords) && own(fact.statement) && [...numbersIn(fact.statement)].every((number) => known.has(number)),
  );
  // What a document says is its facts, each with the words it rests on. The
  // summary is written from memory of them - it swaps two groups' numbers or
  // denies what a fact states - and stands only where no fact was kept.
  const kept = withoutGuessedForms(summary.text.split(SENTENCE_BREAK).filter(own).join(" "), context);
  const answer = { text: facts.length ? firstFacts(facts) : saysSomething(kept) ? kept : "", dropped: summary.dropped };
  // The reader's verdict decides whether the document bears on the question:
  // facts listed under a "silent" verdict are what the document says near the
  // question, not on it - of 151 such readings on a market-research benchmark,
  // one was of a study the answer needed. Without a verdict (a reading cut off
  // before it) what was found decides. Nothing left once gaps and unstated
  // numbers are gone means the document says nothing on it.
  const relevant = output.relevant !== false && (facts.length > 0 || answer.text.length > 0);
  const unverified = answer.dropped + stated.length - facts.length;
  return {
    ...base,
    relevant,
    pagesShown: pagesOf(source.passages.slice(0, shown).map((passage) => passage.page)),
    answer: relevant ? answer.text : "",
    facts: relevant ? facts.map((fact) => ({ ...fact, aspect: fact.aspect > aspects.length ? 0 : fact.aspect })) : [],
    ...(unverified ? { unverified } : {}),
    premiseIssues: output.premiseIssues,
    ...(output.relevant === false && facts.length > 0 ? { silentWithFacts: true } : {}),
    ...(salvaged ? { salvaged: true } : {}),
  };
}

/**
 * Findings as the agent reads them.
 *
 * Problems with the question's assumptions come first, because an answer must
 * open with them. Relevant documents follow, grouped by the folder they sit in
 * when several share one - such documents are usually one study, project or
 * case, and a count of those is a count of folders, not files - and each fact
 * carries the document's own words, so numbers are not carried from memory.
 */
export function renderFindings(
  findings: DocumentFinding[],
  collectionSize?: number,
  options: { aspects?: readonly string[]; counts?: boolean; combines?: boolean; charBudget?: number } = {},
): string {
  const bearing = findings.filter((finding) => finding.relevant);
  // Documents the answer should rest on come first and whole.
  const relevant = [...bearing.filter((finding) => !finding.side), ...bearing.filter((finding) => finding.side)];
  const unread = findings.filter((finding) => finding.failure);
  const silent = findings.filter((finding) => !finding.relevant && !finding.failure);
  const groups = new Map<string, DocumentFinding[]>();
  for (const finding of relevant) {
    const key = finding.group?.trim() || finding.documentName;
    groups.set(key, [...(groups.get(key) ?? []), finding]);
  }
  const grouped = [...groups.values()].some((members) => members.length > 1);
  const filedTwice = relevant.filter((finding) => finding.copies?.files.length).length;
  const lines: string[] = [
    `Read ${findings.length} documents one by one` +
      (collectionSize && collectionSize > findings.length
        ? `, chosen from the collection's ${collectionSize} by their records, the entities the graph found in them and search`
        : "") +
      `: ${relevant.length} bear on the question` +
      (grouped ? `, in ${groups.size} folders` : "") +
      `, ${silent.length} do not${unread.length ? `, ${unread.length} could not be read` : ""}. ` +
      (filedTwice
        ? `${filedTwice === 1 ? "One of those that bear on it is" : `${filedTwice} of those that bear on it are`} filed more than once: each was read once, from one of its files, and is one document to count once - its other files are named with it. `
        : "") +
      "Every document that bears on it is listed below, those the answer should rest on first. Each one's findings are added after your answer, study by study, " +
      "so write what they show together - patterns, comparisons, counts, differences, with their numbers - naming the studies behind each point, " +
      "rather than going through them one by one. Open with what they show. Never say that a document listed below does not bear on the question, " +
      "or that the collection lacks what one of them states. When the question asks which or how many did, found or are something, list and count those whose findings show it - " +
        "even as one part of a broader study - each one named; one that only gives context or mentions it is said to, not counted. " +
      "Each fact is marked with its kind: write a result as a finding, but an expectation as what people expect, intend or would do, a reaction as how people responded to what they were shown, " +
      "a conclusion as what its document concludes or recommends, and a cited fact as its source's - never an expectation, reaction, conclusion or cited fact as an observed result. " +
      "When the question asks what to do, say, communicate or choose, answer that first from the documents' conclusions, naming whose they are, then give the findings behind them.",
  ];
  const aspects = options.aspects ?? [];
  if (aspects.length > 1) {
    lines.push(
      "",
      `The question's parts - cover each, and say so plainly where no document below bears on one: ${aspects.map((aspect, index) => `${index + 1}. ${aspect}`).join("; ")}.`,
    );
  }
  if (options.counts && relevant.length) {
    // Counted here, not by the writer: a list it numbers itself drifts from the total it states.
    const numbered = relevant.map(
      (finding, index) =>
        `${index + 1}. ${finding.documentName}${finding.group ? ` [folder ${finding.group}]` : ""}` +
        (finding.copies?.files.length
          ? `; also filed as ${finding.copies.files.map((file) => `${file.name}${file.folder ? ` [folder ${file.folder}]` : ""}`).join("; ")}`
          : ""),
    );
    lines.push(
      "",
      `The documents that bear on it, counted: ${relevant.length} document${relevant.length === 1 ? "" : "s"} in ${groups.size} folder${groups.size === 1 ? "" : "s"}. ` +
        "Any total you state must match the items you list; when the question's rule admits only some of these, list those and count them.",
      ...numbered,
    );
  }
  // A contradiction is shown only when no document bears on the question,
  // where it is all there is to say. A document that bears on it says what it
  // states in its own answer, and a weaker reader flags every other study as
  // contradicting the question's assumptions - which the answer then rejects.
  const issues = relevant.length
    ? []
    : findings.flatMap((finding) => (finding.premiseIssues ?? []).map((issue) => ({ ...issue, documentName: finding.documentName })));
  if (issues.length) {
    lines.push(
      "",
      "## Problems with the question's assumptions - open the answer with these. Each is what one document states about itself; " +
        "an assumption about the collection as a whole holds when any document listed below supports it",
    );
    for (const issue of issues) {
      lines.push(`- ${issue.verdict}: "${issue.assumption}" - ${issue.why} (${issue.documentName})`);
    }
  }
  const tail: string[] = [];
  if (silent.length) {
    tail.push("", `Say nothing on it: ${silent.map((finding) => finding.documentName).join("; ")}`);
  }
  if (unread.length) {
    tail.push("", `Could not be read: ${unread.map((finding) => finding.documentName).join("; ")}`);
  }
  // Last, where the writer reads it with every finding before it: one given
  // this first writes a short answer from a few of them.
  if (options.combines && relevant.length > 1) {
    tail.push("", FULL_ANSWER);
  }
  // Each document's block - its heading, record and answer, then its facts -
  // fitted to a fair share of what is left, so every document that bears on
  // the question reaches the writer however many there are.
  const blocks = relevant.map((finding) => {
    const head = [
      `${grouped ? "###" : "##"} ${finding.documentName} (${finding.documentId})${finding.side ? " - touches on it" : ""}`,
      ...(finding.copies?.files.length ? [renderCopies(finding.copies.files, finding.copies.differingLines)] : []),
      ...(finding.record ? [`Record: ${finding.record}`] : []),
      // Its facts say it; the sum of them is for the reader of the answer.
      ...(finding.facts.length ? [] : [finding.answer]),
    ];
    const facts = finding.facts.map((fact) => {
      const page = fact.page != null ? `[p${fact.page}] ` : "";
      const kind = fact.kind && fact.kind !== "other" ? `(${fact.kind}) ` : "";
      const aspect = fact.aspect && aspects.length > 1 ? `[part ${fact.aspect}] ` : "";
      const line = `- ${page}${aspect}${kind}${fact.statement}`;
      return { line, quoted: fact.quote.trim() ? `${line} - "${fact.quote.trim()}"` : line };
    });
    return { finding, head, facts };
  });
  const folderLines = grouped ? groups.size * 2 : 0;
  const fixed = [...lines, ...tail].join("\n").length + folderLines * 80;
  const shares = fairShares(
    blocks.map((block) => ({
      size: [...block.head, ...block.facts.map((fact) => fact.quoted)].join("\n").length + 2,
      side: block.finding.side,
    })),
    Math.max(0, (options.charBudget ?? FINDINGS_CHAR_BUDGET) - fixed),
  );
  const rendered = new Map(blocks.map((block, index) => [block.finding, fitBlock(block.head, block.facts, shares[index]!)]));
  for (const [group, members] of groups) {
    if (grouped) {
      lines.push("", `## Folder: ${group} (${members.length} document${members.length === 1 ? "" : "s"})`);
    }
    for (const finding of members) {
      lines.push("", ...rendered.get(finding)!);
    }
  }
  lines.push(...tail);
  return lines.join("\n");
}

/** The part of the budget kept for documents that only touch on the question, when they need it. */
const SIDE_SHARE = 0.25;

/**
 * Each block's share of a budget: all it needs when every block fits. Else the
 * documents whose own work is on the question are served before those that
 * only touch on it - many of which would otherwise cut every document the
 * answer rests on - and within each kind every block keeps the same fraction
 * of what it needs, so a document that found more keeps more.
 */
export function fairShares(blocks: ReadonlyArray<{ size: number; side?: boolean }>, budget: number): number[] {
  const need = (side: boolean) => blocks.reduce((sum, block) => sum + (Boolean(block.side) === side ? block.size : 0), 0);
  const sides = need(true);
  const main = Math.min(need(false), budget - Math.min(sides, budget * SIDE_SHARE));
  const scale = { main: Math.min(1, main / (need(false) || 1)), side: Math.min(1, (budget - main) / (sides || 1)) };
  return blocks.map((block) => Math.floor(block.size * (block.side ? scale.side : scale.main)));
}

/**
 * A document's lines within its share: heading, record and answer first, then
 * its facts with their quotes - or, when those do not fit, without them, since
 * each statement carries its numbers - and then as many as fit, saying how
 * many were left out.
 */
function fitBlock(head: string[], quotedFacts: Array<{ line: string; quoted: string }>, share: number): string[] {
  const full = [...head, ...quotedFacts.map((fact) => fact.quoted)];
  if (full.join("\n").length <= share) {
    return full;
  }
  const facts = quotedFacts.map((fact) => fact.line);
  const out: string[] = [];
  let used = 0;
  for (const line of head) {
    const room = Math.max(200, share - used);
    const text = line.length > room ? `${line.slice(0, room)} …` : line;
    out.push(text);
    used += text.length + 1;
  }
  let kept = 0;
  for (const fact of facts) {
    if (used + fact.length + 1 > share) break;
    out.push(fact);
    used += fact.length + 1;
    kept += 1;
  }
  if (kept < facts.length) {
    out.push(`- (${facts.length - kept} more fact${facts.length - kept === 1 ? "" : "s"} from this document left out for length)`);
  }
  return out;
}

/** One document's finding as the answer shows it after its synthesis. */
export interface StudyFinding {
  documentId: string;
  documentName: string;
  group: string | null;
  answer: string;
  /** Pages its facts rest on. */
  pages: number[];
  /** Its other files, by name and folder, when it is filed more than once. */
  alsoFiledAs?: string[];
}

/** The findings that bear on the question, as the answer lists them study by study. */
export function studyFindings(findings: DocumentFinding[]): StudyFinding[] {
  return findings
    .filter((finding) => finding.relevant && finding.answer.trim())
    .map((finding) => ({
      documentId: finding.documentId,
      documentName: finding.documentName,
      group: finding.group?.trim() || null,
      answer: finding.answer.trim(),
      pages: [...new Set(finding.facts.map((fact) => fact.page).filter((page): page is number => page != null))].sort(
        (left, right) => left - right,
      ),
      ...(finding.copies?.files.length
        ? { alsoFiledAs: finding.copies.files.map((file) => (file.folder ? `${file.name} [folder ${file.folder}]` : file.name)) }
        : {}),
    }));
}

/** The study findings a tool output carries, read defensively since it arrives as plain data. */
export function studyFindingsFromOutput(output: unknown): StudyFinding[] {
  const studies = output && typeof output === "object" ? (output as { studies?: unknown }).studies : undefined;
  if (!Array.isArray(studies)) {
    return [];
  }
  return studies.filter(
    (study): study is StudyFinding =>
      Boolean(study) &&
      typeof study.documentId === "string" &&
      typeof study.documentName === "string" &&
      typeof study.answer === "string" &&
      Array.isArray(study.pages),
  );
}

/**
 * Every document that bears on the question with what it says, grouped by the
 * folder it sits in, so an answer accounts for each of them however it is
 * written: a synthesis across many documents names the ones behind each point,
 * and this lists all of them, those with nothing more to say by name.
 */
export function renderStudies(studies: readonly StudyFinding[]): string {
  if (!studies.length) {
    return "";
  }
  const groups = new Map<string, StudyFinding[]>();
  for (const study of studies.filter((item) => item.answer.trim())) {
    const key = study.group ?? study.documentName;
    groups.set(key, [...(groups.get(key) ?? []), study]);
  }
  const lines = groups.size ? ["## Study by study"] : [];
  for (const [group, members] of groups) {
    lines.push("", `### ${group}`);
    for (const study of members) {
      const pages = study.pages.length ? ` (p. ${study.pages.join(", ")})` : "";
      const also = study.alsoFiledAs?.length ? ` (also filed as ${study.alsoFiledAs.join("; ")})` : "";
      lines.push(study.group ? `- **${study.documentName}**${also}${pages}: ${study.answer}` : `${study.answer}${pages}${also}`);
    }
  }
  const named = studies.filter((item) => !item.answer.trim()).map((study) => study.documentName);
  if (named.length) {
    lines.push(...(lines.length ? [""] : []), `${groups.size ? "Also read, with nothing to add" : "Documents read"}: ${named.join("; ")}.`);
  }
  return lines.join("\n");
}

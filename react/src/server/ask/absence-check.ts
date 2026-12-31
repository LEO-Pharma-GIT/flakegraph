import type { GraphDataset } from "../protocol/schema";
import { documentRecords } from "./card-record";
import { catalogueCards } from "./catalogue";
import type { QuestionScope } from "./question-scope";
import { terms } from "./score";

/**
 * An answer that says something is missing, checked against what the agent
 * left unread and unsearched, before it is given.
 *
 * An answer gives up - "the deck does not state the earlier figure", "no
 * figures for that period", "the premise does not hold: the survey has no
 * respondents there" - from what it read, and what it read is not the
 * collection. Two shapes recur. A document that matches the wave, period or
 * place the question names was listed - by the catalogue, a search, the
 * documents of a data table's study - and never read, while the answer read a
 * neighbouring wave and says the figure is not there, or gives that wave's
 * figures instead. And an answer rejects the question's premise from the one
 * table or document it searched by name, though the collection was never
 * searched and holds a document on just that.
 *
 * Both are seen without a model call: the steps say what was listed, read and
 * searched, the question names its waves, periods and places, and the answer's
 * own words say it gave up. Such an answer is held back once, and the agent
 * first reads those documents, or searches the collection, then writes it again.
 */

/** The prefix of a tool call the agent makes itself, for an answer it held back. */
export const FOLLOW_UP_CALL = "follow-up-";
/** The most unread documents one held-back answer sends the agent to read. */
export const MAX_FOLLOW_UP_DOCUMENTS = 4;
const MAX_SAID_CHARACTERS = 300;

// What an answer says when it gives up on something: that it is not stated,
// shown or available, that a document has, gives or reports none, that it
// cannot be worked out.
const ABSENCE =
  /\b(?:not (?:stated|given|reported|available|provided|shown|included|covered|found|mentioned|listed|broken down|among|in (?:this|the) (?:graph|documents?|collection|passages?))|(?:does|do|did|could|can|is|are)(?:n't| not) (?:state|give|report|provide|show|include|cover|contain|mention|list|exist|hold|break|available|stated)|(?:gives|has|have|had|holds|contains|reports|includes|shows|states) no|(?:no|none of the) (?:[\w-]+ )?(?:documents?|reports?|decks?|sources?|passages?|slides?|pages?)(?: [\w-]+)? (?:states?|gives?|reports?|provides?|shows?|includes?|mentions?|lists?|names?|says?)|no (?:data|figures?|values?|percentages?|numbers?|information|mention|evidence|breakdown|separate)|cannot be (?:calculated|computed|determined|answered|reported|given|confirmed))\b/i;
// What an answer says when it rejects the question's premise.
const PREMISE = /\b(?:premise|assumption)s?\b[^.]{0,80}\b(?:not|wrong|false|incorrect)\b|\b(?:does|do|did)(?:n't| not) exist\b|\bno such\b/i;

// The tools that search the whole collection unless they are given documents.
const COLLECTION_TOOLS = new Set([
  "searchPassages",
  "findDocuments",
  "countDocuments",
  "searchGraph",
  "searchEntities",
  "searchRelations",
  "searchCommunities",
  "searchEvidence",
  "listDocuments",
]);
// The tools that read the documents they are given by id.
const NAMED_READING_TOOLS = new Set(["searchPassages", "findDataColumns", "sqlDataTables", "readEachDocument"]);

const ORDINALS: Record<string, number> = {
  first: 1, "1st": 1, second: 2, "2nd": 2, third: 3, "3rd": 3, fourth: 4, "4th": 4,
  fifth: 5, "5th": 5, sixth: 6, "6th": 6, seventh: 7, "7th": 7, eighth: 8, "8th": 8,
};
const LAUNCH_WAVE = /(?<![\p{L}\p{N}])(pre|post)[\s_-]?launch/giu;
const NUMBERED_WAVE = /(?<![\p{L}\p{N}])w(?:ave)?[\s_-]?(\d{1,2})(?!\d)/giu;
const ORDINAL_WAVE = /(?<![\p{L}\p{N}])(first|1st|second|2nd|third|3rd|fourth|4th|fifth|5th|sixth|6th|seventh|7th|eighth|8th)\s+(?:[\p{L}-]+\s+)?wave/giu;
const BASELINE = /(?<![\p{L}])baseline(?![\p{L}])/iu;
const YEAR = /(?<!\d)((?:19|20)\d\d)(?!\d)/g;
const QUARTER = /(?<![\p{L}\p{N}])([qh][1-4])(?!\d)/giu;
// A month counts as a period only beside a year: "May" alone is a verb as often.
const MONTH_YEAR =
  /(?<![\p{L}])(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[\p{L}]*\.?[\s'’,-]*(?:\d{1,2},?\s*)?(?:(?:19|20)?\d\d)(?!\d)/giu;

/**
 * The waves and periods a text names, each as a key: "wave:pre-launch",
 * "wave:2", "period:2024", "period:dec", "period:q4". A question and a
 * document's name name a wave or period alike, however each writes it.
 */
export function wavesAndPeriods(text: string): Set<string> {
  const found = new Set<string>();
  for (const match of text.matchAll(LAUNCH_WAVE)) found.add(`wave:${match[1]!.toLowerCase()}-launch`);
  for (const match of text.matchAll(NUMBERED_WAVE)) found.add(`wave:${Number(match[1])}`);
  for (const match of text.matchAll(ORDINAL_WAVE)) found.add(`wave:${ORDINALS[match[1]!.toLowerCase()]}`);
  if (BASELINE.test(text)) found.add("wave:baseline");
  for (const match of text.matchAll(YEAR)) found.add(`period:${match[1]}`);
  for (const match of text.matchAll(QUARTER)) found.add(`period:${match[1]!.toLowerCase()}`);
  for (const match of text.matchAll(MONTH_YEAR)) found.add(`period:${match[1]!.toLowerCase()}`);
  return found;
}

/** What the question names that a document can match: its waves, periods and places. */
export interface QuestionFacets {
  facets: Set<string>;
  /** Each place the question names, as search terms. */
  places: { key: string; terms: string[] }[];
  years: Set<string>;
  terms: Set<string>;
}

export function questionFacets(question: string, scope: QuestionScope | undefined): QuestionFacets {
  const facets = wavesAndPeriods(question);
  for (const year of [scope?.filter.fromYear, scope?.filter.toYear]) if (year) facets.add(`period:${year}`);
  const places = (scope?.filter.places ?? [])
    .map((place) => ({ key: `place:${terms(place).join(" ")}`, terms: terms(place) }))
    .filter((place) => place.terms.length > 0);
  for (const place of places) facets.add(place.key);
  const years = new Set([...facets].filter((facet) => /^period:\d{4}$/.test(facet)));
  return { facets, places, years, terms: new Set([...terms(question), ...places.flatMap((place) => place.terms)]) };
}

/** A document as the check matches it: what it is named, dated and placed, as terms and facets. */
interface DocumentLabel {
  terms: Set<string>;
  facets: Set<string>;
  /** Its label and covered period, as terms, for ranking matches. */
  ranked: Set<string>;
}

const labels = new WeakMap<GraphDataset, Map<string, DocumentLabel>>();

/**
 * Each document's label: its name, folder, and its card's title, date and
 * places. These say which wave, period and place a document is of; the
 * period its work covers is left out, because a report of a later wave
 * names the earlier one it compares with.
 */
function documentLabels(dataset: GraphDataset): Map<string, DocumentLabel> {
  const cached = labels.get(dataset);
  if (cached) return cached;
  const records = documentRecords(dataset);
  const built = new Map<string, DocumentLabel>();
  for (const card of catalogueCards(dataset)) {
    const record = records.get(card.documentId);
    const fields = record
      ? [record.title, record.date, ...record.places]
      : (card.card ?? "").split("\n").filter((line) => /^(?:Title|Date|Places):/.test(line));
    const label = [card.name, card.folder ?? "", ...fields].join("\n");
    const own = new Set(terms(label));
    built.set(card.documentId, {
      terms: own,
      facets: wavesAndPeriods(label),
      ranked: new Set([...own, ...terms(record?.period ?? "")]),
    });
  }
  labels.set(dataset, built);
  return built;
}

/** What a document is called: its name and, when its card has one, its title. */
function documentNames(dataset: GraphDataset, documentId: string): string[] {
  const card = catalogueCards(dataset).find((item) => item.documentId === documentId);
  const title = documentRecords(dataset).get(documentId)?.title;
  return [card?.name ?? "", title ?? ""].map((name) => name.trim()).filter(Boolean);
}

/** The facets of the question a document's label carries. */
function carried(label: DocumentLabel, question: QuestionFacets): Set<string> {
  const found = new Set([...label.facets].filter((facet) => question.facets.has(facet)));
  for (const place of question.places) if (place.terms.every((term) => label.terms.has(term))) found.add(place.key);
  return found;
}

/** A tool call that ran, as a step records it. */
export interface StepToolResult {
  toolName: string;
  input?: unknown;
  output: unknown;
}

/** What the steps so far listed, read and searched. */
export interface EvidenceSeen {
  /** Documents a tool named: in search results, catalogue listings and counts, and the documents of a data table's study. */
  listed: Set<string>;
  /** Documents read one by one, searched or queried by id, or read through their quotes. */
  read: Set<string>;
  /** Whether any search went beyond documents named by id. */
  searchedCollection: boolean;
}

// Where a tool's output names documents: lists of ids, and the rows of passages, quotes, readings and listings.
const ID_LISTS = ["documentIds", "linkedDocumentIds", "readDocumentIds"] as const;
const ROW_LISTS = ["passages", "citations", "studies", "documents"] as const;

/** The documents a tool's output names, outside what a step only considered. */
function documentsNamed(output: Record<string, unknown>): string[] {
  const ids = ID_LISTS.flatMap((key) => (Array.isArray(output[key]) ? output[key] : []));
  for (const key of ROW_LISTS) {
    for (const row of Array.isArray(output[key]) ? output[key] : []) {
      const { documentId, id } = (row ?? {}) as { documentId?: unknown; id?: unknown };
      ids.push(key === "documents" ? id : documentId);
    }
  }
  return ids.filter((id): id is string => typeof id === "string");
}

export function evidenceSeen(results: readonly StepToolResult[]): EvidenceSeen {
  const listed = new Set<string>();
  const read = new Set<string>();
  let searchedCollection = false;
  for (const result of results) {
    const input = (result.input && typeof result.input === "object" ? result.input : {}) as { documentIds?: unknown; documentId?: unknown };
    const named = Array.isArray(input.documentIds) ? input.documentIds.filter((id): id is string => typeof id === "string") : [];
    const output = (result.output && typeof result.output === "object" ? result.output : {}) as Record<string, unknown>;
    for (const id of documentsNamed(output)) listed.add(id);
    if (result.toolName === "readEachDocument") {
      const each = Array.isArray(output.readDocumentIds) ? output.readDocumentIds.filter((id): id is string => typeof id === "string") : named;
      for (const id of each) read.add(id);
      // A reading that chose its documents chose them from the collection.
      searchedCollection ||= Boolean(output.selection);
    } else if (NAMED_READING_TOOLS.has(result.toolName)) {
      for (const id of named) read.add(id);
    }
    if (result.toolName === "readDocumentEvidence" && typeof input.documentId === "string") read.add(input.documentId);
    searchedCollection ||= COLLECTION_TOOLS.has(result.toolName) && named.length === 0;
  }
  return { listed, read, searchedCollection };
}

/**
 * The listed documents nobody read that match what the question names, best
 * first: each carries one of the places and years the question names, when it
 * names any, and a wave, period or place of the question that none of the
 * documents read carries. Those carrying the most of the question's facets,
 * then sharing the most of its words, are kept; the rest are a weaker match.
 * Each comes with the facets it adds to what was read.
 */
export function unreadMatches(dataset: GraphDataset, question: QuestionFacets, seen: EvidenceSeen): { documentId: string; adds: Set<string> }[] {
  if (question.facets.size === 0) return [];
  const all = documentLabels(dataset);
  const readFacets = new Set([...seen.read].flatMap((id) => (all.has(id) ? [...carried(all.get(id)!, question)] : [])));
  const matches: { id: string; facets: number; words: number; adds: Set<string> }[] = [];
  for (const id of seen.listed) {
    const label = all.get(id);
    if (!label || seen.read.has(id)) continue;
    const facets = carried(label, question);
    if (question.places.length && !question.places.some((place) => facets.has(place.key))) continue;
    if (question.years.size && ![...question.years].some((year) => facets.has(year))) continue;
    const adds = new Set([...facets].filter((facet) => !readFacets.has(facet)));
    if (!adds.size) continue;
    matches.push({ id, facets: facets.size, words: [...question.terms].filter((term) => label.ranked.has(term)).length, adds });
  }
  matches.sort((left, right) => right.facets - left.facets || right.words - left.words);
  const best = matches[0];
  return matches
    .filter((match) => match.facets === best?.facets && match.words === best.words)
    .slice(0, MAX_FOLLOW_UP_DOCUMENTS)
    .map((match) => ({ documentId: match.id, adds: match.adds }));
}

/** The most statements of absence one answer is searched again for. */
const MAX_ABSENCES = 6;

/**
 * What an answer says is missing, each as words to search for: its sentences
 * of absence without the words that deny, so that a passage stating the very
 * thing is close to them. A sentence that says little besides is passed over.
 */
export function absencesIn(answer: string): { said: string; query: string }[] {
  const found: { said: string; query: string }[] = [];
  for (const sentence of sentences(answer)) {
    const plain = sentence.replace(/[*_`#]+/g, "").replace(/^[-\s]+/, "");
    const at = plain.search(ABSENCE);
    if (at < 0) continue;
    // Of a long sentence, the stretch that says what is missing: some words before the denial, and what follows it.
    const from = plain.length > MAX_SAID_CHARACTERS && at > MAX_SAID_CHARACTERS / 2 ? plain.indexOf(" ", at - MAX_SAID_CHARACTERS / 2) + 1 : 0;
    const said = clip(plain.slice(from));
    const query = said.replace(ABSENCE, " ").replace(/\s+/g, " ").trim();
    if (terms(query).length >= 3 && !found.some((one) => one.query === query)) found.push({ said, query });
  }
  return found.slice(0, MAX_ABSENCES);
}

/** The answer's sentences, split where a sentence, list item or line ends. */
function sentences(text: string): string[] {
  return text
    .split(/(?<=[.!?])\s+|\n+/)
    .map((sentence) => sentence.trim())
    .filter(Boolean);
}

const clip = (sentence: string) => (sentence.length > MAX_SAID_CHARACTERS ? `${sentence.slice(0, MAX_SAID_CHARACTERS)}...` : sentence);

/** Whether a text names one of the given facets: a wave, period or place. */
function named(text: string, facets: ReadonlySet<string>, question: QuestionFacets): boolean {
  const own = new Set(terms(text));
  return (
    [...wavesAndPeriods(text)].some((facet) => facets.has(facet)) ||
    question.places.some((place) => facets.has(place.key) && place.terms.every((term) => own.has(term)))
  );
}

/**
 * The first sentence of an answer that says something is not stated, shown or
 * available, or rejects the question's premise, about one of the given
 * facets - the facet in the sentence or the one before it - or anywhere in an
 * answer that names one of the given documents; null when there is none. An
 * answer that says one detail is not given, about nothing an unread document
 * would add, is not held back.
 */
export function absenceClaimed(answer: string, about: { facets: ReadonlySet<string>; question: QuestionFacets; names: readonly string[] }): string | null {
  const lines = sentences(answer);
  const naming = about.names.some((name) => name.length > 0 && answer.includes(name));
  const sentence = lines.find(
    (line, index) =>
      (ABSENCE.test(line) || PREMISE.test(line)) &&
      (naming || named(line, about.facets, about.question) || (index > 0 && named(lines[index - 1]!, about.facets, about.question))),
  );
  return sentence ? clip(sentence) : null;
}

/**
 * The first sentence of an answer that rejects the question's premise, or says
 * a wave, period or place the question names is absent; null when none does.
 */
export function premiseRejected(answer: string, question: QuestionFacets): string | null {
  const sentence = sentences(answer).find((line) => PREMISE.test(line) || (ABSENCE.test(line) && named(line, question.facets, question)));
  return sentence ? clip(sentence) : null;
}

/** The tool call an answer that gave up too soon is replaced with. */
export interface FollowUpCall {
  toolName: "readEachDocument" | "searchPassages";
  input: Record<string, unknown>;
  /** What the answer said, for the note that asks for it again. */
  said: string;
}

/**
 * What an answer is checked for before it is given: the documents it would be
 * sent to read and whether it rests on named documents alone. Null when no
 * answer could be sent anywhere, so it streams as it is written.
 */
export interface AbsenceCheck {
  check: (answer: string) => FollowUpCall | null;
}

export function absenceCheck(args: {
  dataset: GraphDataset;
  question: string;
  scope?: QuestionScope;
  results: readonly StepToolResult[];
  /** Which follow-ups this question has already had: each is made once. */
  made: { read: boolean; search: boolean };
}): AbsenceCheck | null {
  const asked = args.question.trim();
  if (!asked) return null;
  const facets = questionFacets(asked, args.scope);
  const seen = evidenceSeen(args.results);
  const unread = args.made.read ? [] : unreadMatches(args.dataset, facets, seen);
  const search = !args.made.search && !seen.searchedCollection && args.results.length > 0;
  if (!unread.length && !search) return null;
  const about = {
    facets: new Set(unread.flatMap((match) => [...match.adds])),
    question: facets,
    names: unread.flatMap((match) => documentNames(args.dataset, match.documentId)),
  };
  return {
    check: (answer) => {
      const gaveUp = unread.length ? absenceClaimed(answer, about) : null;
      if (gaveUp) {
        return { toolName: "readEachDocument", input: { question: asked, documentIds: unread.map((match) => match.documentId) }, said: gaveUp };
      }
      const rejected = search ? premiseRejected(answer, facets) : null;
      return rejected ? { toolName: "searchPassages", input: { query: asked }, said: rejected } : null;
    },
  };
}

/** What the agent is told after a follow-up, when it writes the answer again. */
export function followUpNote(call: FollowUpCall): string {
  const said = `Your answer said: "${call.said}"`;
  return call.toolName === "readEachDocument"
    ? `${said} It was held back: documents that match what the question names - its wave, period or place - had been listed and not read. They are read above. ` +
        "Write the answer again from everything read. What the documents read still do not show, say is not shown in them, naming them - never as missing from the collection."
    : `${said} It was held back: it rested on documents searched by name, and the collection itself had not been searched. The search above covers the whole collection. ` +
        "What one table or document lacks, another may hold: read the documents it found that bear on the question, then write the answer again. " +
        "Reject the question's premise only where a document states the opposite; what the documents read do not show, say is not shown in them.";
}

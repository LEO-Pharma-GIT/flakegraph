import { documentDisplayName } from "@/lib/evidence";
import type { GraphDataset } from "../protocol/schema";
import { Bm25Index } from "./bm25";
import { documentRecords, organizationsIn, recordYear, renderRecord, type DocumentRecord, type OrganizationRole } from "./card-record";
import { documentCopies, renderCopies } from "./copies";
import { asString } from "./score";

/**
 * The graph's documents as a catalogue: each one's name, where it sits, and the
 * card the pipeline wrote for it (what it is, what it covers, what it finds).
 *
 * Questions about the documents themselves - which of them cover a market, how
 * many surveyed a group, what each concluded - are answered from the cards
 * before any passage is read, and they decide which documents a question
 * spanning many of them reads one by one.
 */

/** The most cards one listing returns. */
export const CATALOGUE_MAX_CARDS = 80;
/** How much of one card a listing shows. */
export const CATALOGUE_CARD_CHAR_LIMIT = 1_600;

export interface CatalogueCard {
  documentId: string;
  name: string;
  location: string;
  /** The folder the document sits in, when the graph records one. */
  folder: string | null;
  card: string | null;
}

interface Catalogue {
  cards: CatalogueCard[];
  index: Bm25Index;
}

const catalogues = new WeakMap<GraphDataset, Catalogue>();

/** Every document of the graph with its card, in the graph's order. */
export function catalogueCards(dataset: GraphDataset): CatalogueCard[] {
  return catalogue(dataset).cards;
}

function catalogue(dataset: GraphDataset): Catalogue {
  const cached = catalogues.get(dataset);
  if (cached) {
    return cached;
  }
  const cards = dataset.documents.map((row) => {
    const source = asString(row.source_uri ?? row.path);
    const summary = asString(row.summary).trim();
    return {
      documentId: asString(row.id ?? row.file_id),
      name: documentDisplayName(row),
      location: asString(row.folder) || source,
      folder: asString(row.folder).trim() || null,
      card: summary || null,
    };
  });
  const built = {
    cards,
    index: new Bm25Index(cards.map((card) => `${card.name}\n${card.location}\n${card.card ?? ""}`)),
  };
  catalogues.set(dataset, built);
  return built;
}

/**
 * The cards matching a query, best first, or every card when there is no
 * query; restricted to the given documents when there are any. The listing
 * says how many distinct documents the matching files are, and names the
 * other files of each listed document that is filed more than once.
 */
export function findDocuments(
  dataset: GraphDataset,
  options: { query?: string; documentIds?: readonly string[]; limit?: number } = {},
): CardListing {
  const { cards, index } = catalogue(dataset);
  const allowed = options.documentIds?.length ? new Set(options.documentIds) : null;
  const limit = Math.min(options.limit ?? CATALOGUE_MAX_CARDS, CATALOGUE_MAX_CARDS);
  const eligible = (position: number) => !allowed || allowed.has(cards[position]!.documentId);
  const query = options.query?.trim();
  const matched = query
    ? index.search(query, cards.length, eligible).map((hit) => cards[hit.position]!)
    : cards.filter((_card, position) => eligible(position));
  const listed = matched.slice(0, limit);
  return {
    cards: listed,
    total: cards.length,
    matched: matched.length,
    distinct: distinctCards(dataset, matched).length,
    copies: copiesOf(dataset, listed.map((card) => card.documentId)),
  };
}

export interface CardListing {
  cards: CatalogueCard[];
  total: number;
  matched: number;
  /** How many documents the matching files hold, a document filed more than once counted once. */
  distinct?: number;
  /** The copies of the listed documents that are filed more than once. */
  copies?: ReadonlyMap<string, CatalogueCopies>;
}

/**
 * Cards as the agent reads them: one heading per document, then its card. A
 * document filed more than once is shown once, under the first of its files
 * listed, with the others named.
 */
export function renderCards(result: CardListing): string {
  const copies = result.copies ?? new Map<string, CatalogueCopies>();
  const shown = new Set<string>();
  const cards = result.cards.filter((card) => {
    if (shown.has(card.documentId)) return false;
    for (const copy of copies.get(card.documentId)?.cards ?? []) shown.add(copy.documentId);
    return true;
  });
  const distinct = result.distinct ?? result.matched;
  const lines = [
    `${result.matched} of ${result.total} documents match` +
      (distinct < result.matched ? `, which are ${distinct} distinct documents: ${copyCount(result.matched - distinct)} of another that matches` : "") +
      `; showing ${cards.length}.`,
  ];
  for (const card of cards) {
    lines.push("", `## ${card.name} (${card.documentId})`);
    if (card.location && card.location !== card.name) {
      lines.push(`Location: ${card.location}`);
    }
    const copy = copies.get(card.documentId);
    if (copy) {
      lines.push(renderCopies(copy.cards, copy.differingLines));
    }
    lines.push(card.card ? card.card.slice(0, CATALOGUE_CARD_CHAR_LIMIT) : "(no card)");
  }
  return lines.join("\n");
}

function copyCount(count: number): string {
  return count === 1 ? "1 is a copy" : `${count} are copies`;
}

/** The other files of a document filed more than once, and how much their text differs from its own. */
export interface CatalogueCopies {
  cards: CatalogueCard[];
  differingLines: number;
}

/** Per document of these that is filed more than once, its other files, in the graph's order. */
export function copiesOf(dataset: GraphDataset, documentIds: Iterable<string>): Map<string, CatalogueCopies> {
  const { groupOf } = documentCopies(dataset);
  const result = new Map<string, CatalogueCopies>();
  if (!groupOf.size) return result;
  const cardById = new Map(catalogue(dataset).cards.map((card) => [card.documentId, card]));
  for (const documentId of documentIds) {
    const group = groupOf.get(documentId);
    if (!group || result.has(documentId)) continue;
    const cards = group.documentIds.flatMap((id) => (id !== documentId && cardById.has(id) ? [cardById.get(id)!] : []));
    if (cards.length) result.set(documentId, { cards, differingLines: group.differingLines });
  }
  return result;
}

/**
 * The cards without the copies of a document already among them: each
 * document once, as the first of its files in the list. A document filed
 * twice is read and counted once.
 */
export function distinctCards<T extends Pick<CatalogueCard, "documentId">>(dataset: GraphDataset, cards: readonly T[]): T[] {
  const { groupOf } = documentCopies(dataset);
  if (!groupOf.size) return [...cards];
  const seen = new Set<readonly string[]>();
  return cards.filter((card) => {
    const group = groupOf.get(card.documentId)?.documentIds;
    if (!group) return true;
    if (seen.has(group)) return false;
    seen.add(group);
    return true;
  });
}

/** What a catalogue query matches documents on; every given condition must hold. */
export interface CatalogueFilter {
  /** Any of these organizations, in the given role when there is one. */
  organizations?: readonly string[];
  role?: OrganizationRole;
  /** Any of these places. */
  places?: readonly string[];
  /** Dated in these years, inclusive. */
  fromYear?: number;
  toYear?: number;
  /** Only documents whose date the document itself states, not one from its file name or a wave or period label. */
  statedDate?: boolean;
  /** A sampled group whose name holds any of these words. */
  samples?: readonly string[];
  /** Words the document's type must hold. */
  documentType?: string;
  /** Words to rank and match by in name, location and card text. */
  text?: string;
  documentIds?: readonly string[];
}

export const CATALOGUE_GROUPS = ["author", "commissioner", "subject", "source", "place", "year", "type", "folder"] as const;
export type CatalogueGroup = (typeof CATALOGUE_GROUPS)[number];

export interface CatalogueMatch {
  card: CatalogueCard;
  record: DocumentRecord | null;
}

export interface CatalogueGroupCount {
  /** The group's name: its most frequent spelling. */
  value: string;
  documents: CatalogueMatch[];
  /** Each spelling counted under the group, with its documents, most frequent first. */
  variants: { value: string; documents: number }[];
  /** How many distinct documents the group's documents are: a document filed more than once counts once. */
  distinct?: number;
}

export interface CatalogueQueryResult {
  matches: CatalogueMatch[];
  total: number;
  /** Documents without a record: they can match only on text and document ids. */
  withoutRecord: number;
  /** Documents left out by a stated-date filter only because their records do not say where their date comes from. */
  unknownDateSource: number;
  groups: CatalogueGroupCount[] | null;
  /** The copies of the matching documents that are filed more than once. */
  copies?: ReadonlyMap<string, CatalogueCopies>;
}

/** A name as compared: lower case, accents and punctuation gone, spaces single. */
export function normalName(value: string): string {
  return value
    .normalize("NFKD")
    .replace(/\p{M}/gu, "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
}

function holdsAny(values: readonly string[], wanted: readonly string[] | undefined): boolean {
  if (!wanted?.length) {
    return true;
  }
  const have = values.map(normalName);
  return wanted.map(normalName).some((name) => name && have.some((value) => value.includes(name) || (value && name.includes(value))));
}

/**
 * The documents whose records match a filter, optionally grouped by a field:
 * who prepared them, for whom, whom they discuss or cite, where, when, what
 * kind, which folder. A document with no record matches only a filter on text
 * or ids.
 */
export function queryCatalogue(
  dataset: GraphDataset,
  filter: CatalogueFilter,
  groupBy?: CatalogueGroup,
): CatalogueQueryResult {
  const { cards, index } = catalogue(dataset);
  const recordsById = documentRecords(dataset);
  const allowed = filter.documentIds?.length ? new Set(filter.documentIds) : null;
  const structured =
    Boolean(filter.organizations?.length) ||
    Boolean(filter.places?.length) ||
    Boolean(filter.samples?.length) ||
    filter.fromYear != null ||
    filter.toYear != null ||
    Boolean(filter.statedDate) ||
    Boolean(filter.documentType?.trim()) ||
    Boolean(filter.role);
  const text = filter.text?.trim();
  const textHits = text ? new Set(index.search(text, cards.length).map((hit) => hit.position)) : null;
  const matches: CatalogueMatch[] = [];
  let withoutRecord = 0;
  let unknownDateSource = 0;
  cards.forEach((card, position) => {
    const record = recordsById.get(card.documentId) ?? null;
    if (!record) withoutRecord += 1;
    if (allowed && !allowed.has(card.documentId)) return;
    if (textHits && !textHits.has(position)) return;
    if (structured) {
      if (!record) return;
      const organizations = record.organizations
        .filter((item) => !filter.role || item.role === filter.role)
        .map((item) => item.name);
      if (filter.role && !filter.organizations?.length && organizations.length === 0) return;
      if (!holdsAny(organizations, filter.organizations)) return;
      if (!holdsAny(record.places, filter.places)) return;
      if (!holdsAny(record.samples.map((sample) => sample.group), filter.samples)) return;
      if (filter.documentType?.trim() && !normalName(record.documentType).includes(normalName(filter.documentType))) return;
      const year = recordYear(record);
      if ((filter.fromYear != null || filter.toYear != null) && year == null) return;
      if (filter.fromYear != null && year! < filter.fromYear) return;
      if (filter.toYear != null && year! > filter.toYear) return;
      if (filter.statedDate && record.dateSource !== "document") {
        if (record.dateSource === "unknown") unknownDateSource += 1;
        return;
      }
    }
    matches.push({ card, record });
  });
  const distinct = (documents: readonly CatalogueMatch[]) => distinctCards(dataset, documents.map((match) => match.card)).length;
  return {
    matches,
    total: cards.length,
    withoutRecord,
    unknownDateSource,
    groups: groupBy ? groupMatches(matches, groupBy, distinct) : null,
    copies: copiesOf(dataset, matches.map((match) => match.card.documentId)),
  };
}

function groupValues(match: CatalogueMatch, groupBy: CatalogueGroup): string[] {
  const record = match.record;
  switch (groupBy) {
    case "folder":
      return [match.card.folder ?? "(no folder)"];
    case "year":
      return [record ? String(recordYear(record) ?? "(undated)") : "(no record)"];
    case "type":
      return [record?.documentType || "(no type)"];
    case "place":
      return record?.places.length ? record.places : ["(no place)"];
    default:
      return record ? organizationsIn(record, groupBy) : [];
  }
}

const LEGAL_FORMS = /\b(ltd|limited|inc|gmbh|llc|plc|ag|sa|a s)\b/g;

/**
 * Words that qualify an organization's name rather than tell it apart: the
 * kind of company, the line of work, a country or region office. "Acme UK",
 * "Acme Research Ltd" and "Acme Health" are one organization's spellings.
 */
const NAME_QUALIFIERS = new Set([
  ...["co", "corp", "corporation", "company", "group", "holdings"],
  ...["research", "health", "healthcare", "insight", "insights", "consulting", "consultancy", "consultants", "analytics", "pharma"],
  ...["international", "global", "worldwide", "uk", "us", "usa", "eu", "europe", "emea", "apac", "latam", "team", "agency"],
]);

/**
 * The part of an organization's name that tells it apart: without a bracketed
 * note ("Acme (data team)"), a dash or colon heading a unit ("Acme Health -
 * survey team"), or trailing qualifiers. A name made only of qualifiers - "Global
 * Health" - is kept whole.
 */
export function organizationKey(value: string): string {
  const head = value.replace(/\([^)]*\)|\[[^\]]*\]/g, " ").split(/\s[-\u2013\u2014:|]\s|:\s/)[0] ?? value;
  const words = normalName(head).replace(LEGAL_FORMS, " ").split(" ").filter(Boolean);
  if (!words.length) return normalName(value);
  if (!NAME_QUALIFIERS.has(words[0]!)) {
    while (words.length > 1 && NAME_QUALIFIERS.has(words[words.length - 1]!)) words.pop();
  }
  return words.join(" ");
}

interface GroupBuild {
  documents: CatalogueMatch[];
  /** Each spelling's documents, in the order first seen. */
  spellings: Map<string, Set<CatalogueMatch>>;
}

function groupMatches(
  matches: CatalogueMatch[],
  groupBy: CatalogueGroup,
  distinct: (documents: readonly CatalogueMatch[]) => number,
): CatalogueGroupCount[] {
  const organizations = groupBy !== "folder" && groupBy !== "year" && groupBy !== "type" && groupBy !== "place";
  // Spellings of one name fall together: case, punctuation and a trailing legal form for any field, and an
  // organization's qualifiers - its office, line of work or unit - for an organization.
  const groups = new Map<string, GroupBuild>();
  for (const match of matches) {
    for (const value of new Set(groupValues(match, groupBy))) {
      const key = (organizations ? organizationKey(value) : normalName(value).replace(LEGAL_FORMS, "").trim()) || value;
      const group: GroupBuild = groups.get(key) ?? { documents: [], spellings: new Map() };
      if (!group.documents.includes(match)) group.documents.push(match);
      const spelling = group.spellings.get(value) ?? new Set<CatalogueMatch>();
      group.spellings.set(value, spelling.add(match));
      groups.set(key, group);
    }
  }
  if (organizations) {
    mergeShortNames(groups);
  }
  // Ranked by distinct documents, so a document filed twice does not lift its group above another's.
  return [...groups.values()]
    .map((group) => {
      // Most documents first; a tie keeps the order first seen, which a stable sort leaves.
      const variants = [...group.spellings]
        .map(([value, documents]) => ({ value, documents: documents.size }))
        .sort((a, b) => b.documents - a.documents);
      return { value: variants[0]!.value, documents: group.documents, variants, distinct: distinct(group.documents) };
    })
    .sort((a, b) => b.distinct - a.distinct || b.documents.length - a.documents.length || a.value.localeCompare(b.value));
}

/**
 * An organization named with and without more words - "Acme" and "Acme
 * Field Services" - is one organization: a name whose words begin longer names
 * takes them in, every spelling shown.
 */
function mergeShortNames(groups: Map<string, GroupBuild>): void {
  const keys = [...groups.keys()].sort((a, b) => a.length - b.length);
  for (const key of keys) {
    if (!groups.has(key)) continue;
    for (const other of keys) {
      if (other === key || !other.startsWith(`${key} `) || !groups.has(other)) continue;
      const into = groups.get(key)!;
      const from = groups.get(other)!;
      for (const document of from.documents) if (!into.documents.includes(document)) into.documents.push(document);
      for (const [value, documents] of from.spellings) {
        const spelling = into.spellings.get(value) ?? new Set<CatalogueMatch>();
        for (const document of documents) spelling.add(document);
        into.spellings.set(value, spelling);
      }
      groups.delete(other);
    }
  }
}

const ROLE_WORDS: Partial<Record<OrganizationRole, string>> = { author: "prepared by", commissioner: "made for" };

/**
 * The documents whose records say they were prepared by, or made for, an
 * organization a question names, for a reading of documents one by one. A
 * reader can take the organization asked about for one its document does
 * name - an agency's initials, a parent company - and the answer then counts
 * it; the records count only what each document states, and a document they
 * miss is counted from its own words. Null when the question names no such
 * organization or no record matches.
 */
export function recordedRole(dataset: GraphDataset, filter: { organizations: readonly string[]; role: OrganizationRole | null }): string | null {
  const words = filter.role ? ROLE_WORDS[filter.role] : undefined;
  if (!words || !filter.organizations.length) return null;
  const { matches, copies } = queryCatalogue(dataset, { organizations: filter.organizations, role: filter.role! });
  if (!matches.length) return null;
  const named = filter.organizations.join(" or ");
  const listed = distinctCards(dataset, matches.map((match) => match.card));
  const files = matches.length > listed.length ? `, in ${matches.length} files` : "";
  return [
    `By their records, ${listed.length} document${listed.length === 1 ? " is" : "s are"} ${words} ${named}${files}:`,
    ...listed.flatMap((card, index) => {
      const copy = copies?.get(card.documentId);
      return [`${index + 1}. ${card.name}${card.folder ? ` [folder ${card.folder}]` : ""}`, ...(copy ? [`   ${renderCopies(copy.cards, copy.differingLines)}`] : [])];
    }),
    `Count another document as ${words} ${named} only where a quote from it says so; a reading that says so without such a quote is not enough.`,
  ].join("\n");
}

/**
 * A catalogue query's result as the agent reads it: the counts first, then
 * each document's record. A document filed more than once is numbered once,
 * its other files named under it, so the numbers count documents, not files.
 */
export function renderCatalogueQuery(result: CatalogueQueryResult, groupBy?: CatalogueGroup): string {
  const copies = result.copies ?? new Map<string, CatalogueCopies>();
  // Each document once, under the first of its files that matches; its other files are named under it.
  const copyOf = new Map<string, string>();
  const listed = result.matches.filter((match) => {
    if (copyOf.has(match.card.documentId)) return false;
    for (const copy of copies.get(match.card.documentId)?.cards ?? []) copyOf.set(copy.documentId, match.card.documentId);
    return true;
  });
  const folderCount = (matches: readonly CatalogueMatch[]) => {
    const size = new Set(matches.map((match) => match.card.folder ?? match.card.documentId)).size;
    return `${size} folder${size === 1 ? "" : "s"}`;
  };
  const lines = [
    `${result.matches.length} of ${result.total} documents match, in ${folderCount(result.matches)}.` +
      (listed.length < result.matches.length
        ? ` Of them, ${copyCount(result.matches.length - listed.length)} of another that matches - one document filed again, in another folder or under another name - ` +
          `so they are ${listed.length} distinct documents, in ${folderCount(listed)}: count each once.`
        : "") +
      (result.withoutRecord ? ` ${result.withoutRecord} documents have no record and match only by text.` : "") +
      (result.unknownDateSource
        ? ` ${result.unknownDateSource} more match all else but their records do not say where their date comes from; read them to see whether they state it.`
        : ""),
  ];
  if (result.groups && groupBy) {
    lines.push(
      "",
      `By ${groupBy} - counted from the documents' records, which can miss what a document states: where a reading of a document names one its record lacks, count it too.` +
        (listed.length < result.matches.length ? " Files that are one document are joined by \" = \" and counted once." : ""),
    );
    for (const group of result.groups) {
      const distinct = group.distinct ?? group.documents.length;
      const inGroup = new Set(group.documents.map((match) => match.card.documentId));
      const names = group.documents.flatMap((match) => {
        const original = copyOf.get(match.card.documentId);
        if (original && inGroup.has(original)) return [];
        const alike = (copies.get(match.card.documentId)?.cards ?? []).filter((card) => inGroup.has(card.documentId));
        return [[match.card, ...alike].map((card) => card.name).join(" = ")];
      });
      const count = distinct < group.documents.length ? `${distinct} documents in ${group.documents.length} files` : String(distinct);
      lines.push(`- ${group.value}: ${count} (${names.join("; ")})`);
      if (group.variants.length > 1) {
        lines.push(`  counted together as ${group.variants.map((variant) => `${variant.value} (${variant.documents})`).join("; ")}`);
      }
    }
  }
  lines.push("", "Documents:");
  listed.slice(0, CATALOGUE_MAX_CARDS).forEach((match, index) => {
    const fields = match.record ? renderRecord(match.record) : "no record";
    const folder = match.card.folder ? ` [folder ${match.card.folder}]` : "";
    lines.push(`${index + 1}. ${match.card.name} (${match.card.documentId})${folder}: ${fields}`);
    const copy = copies.get(match.card.documentId);
    if (copy) lines.push(`   ${renderCopies(copy.cards, copy.differingLines)}`);
  });
  if (listed.length > CATALOGUE_MAX_CARDS) {
    lines.push(`... and ${listed.length - CATALOGUE_MAX_CARDS} more.`);
  }
  return lines.join("\n");
}

/**
 * Which documents a question that spans many of them reads one by one.
 *
 * Reading every document of a graph for every question does not scale: it is
 * the most expensive step there is, and most documents say nothing on most
 * questions. The graph was built by reading every document once, so the
 * choice is made from what that reading left, cheapest and surest first:
 *
 * 1. Records - the documents whose card records match the conditions the
 *    question sets (who prepared them, for whom, where, when, whom they sampled).
 * 2. Entities - the documents in which the graph found the things the question
 *    names, under any of their aliases.
 * 3. Search - the documents whose cards and passages
 *    best match the question's words and meaning, ranked together.
 * 4. Screen - the search candidates' cards, read in batches by the reader model
 *    without thinking first, which keeps every one that may bear on the
 *    question; when unsure it keeps it, and a batch that fails is kept whole.
 *
 * Records and entities are kept unscreened: they match the question exactly.
 * An entity found in most of the graph's documents is not selective and only
 * ranks.
 */

import { generateText, Output } from "ai";
import { z } from "zod";
import type { GraphDataset } from "../protocol/schema";
import { documentRecords } from "./card-record";
import { catalogueCards, distinctCards, findDocuments, normalName, queryCatalogue, type CatalogueCard, type CatalogueFilter } from "./catalogue";
import { documentCopies } from "./copies";
import type { AskEmbedding } from "./embedding-model";
import { errorMessage } from "./errors";
import { resolveReaderModel, WITHOUT_REASONING } from "./model";
import { searchPassages } from "./passages";
import { PER_DOCUMENT_MAX_DOCUMENTS, sharedGate } from "./per-document";
import type { QuestionScope } from "./question-scope";
import { fuseRankings } from "./ranking";
import { asString, asStringArray } from "./score";

/** Search candidates screened for a question about the collection as a whole, and for one about several documents. */
export const SCREENED_FOR_COLLECTION = 60;
export const SCREENED_FOR_SEVERAL = 40;
/** Cards one screening call reads. */
export const SCREEN_BATCH = 10;
const SCREEN_CARD_CHARACTERS = 900;
const SCREEN_TIMEOUT_MS = 10 * 60_000;
const SCREEN_MAX_OUTPUT_TOKENS = 300;
/** Passages ranked to rank documents by. */
const SEARCH_PASSAGES = 200;
/** An entity found in more than this share of the documents only ranks them. */
const SELECTIVE_SHARE = 0.5;
/** The fewest letters a name needs to match inside a longer one. */
const MIN_CONTAINED_NAME = 4;

export interface DocumentSelection {
  cards: CatalogueCard[];
  /** The documents records and entities chose exactly, unscreened. */
  exact: Set<string>;
  /** How many documents each step proposed and kept. */
  trace: {
    total: number;
    records: number;
    entities: number;
    searched: number;
    screened: number;
    chosen: number;
    /** For diagnosis: the documents each step chose, by id - exact matches, search candidates, and those the screen kept. */
    exactIds?: string[];
    candidateIds?: string[];
    keptIds?: string[];
  };
}

interface EntityIndex {
  names: { name: string; documents: Set<string> }[];
}

const entityIndexes = new WeakMap<GraphDataset, EntityIndex>();

/** Each node's names - its name and aliases, as compared - with the documents it was found in. */
function entityIndex(dataset: GraphDataset): EntityIndex {
  const cached = entityIndexes.get(dataset);
  if (cached) return cached;
  const documentOfChunk = new Map<string, string>();
  for (const chunk of dataset.chunks) {
    documentOfChunk.set(asString(chunk.id ?? chunk.chunk_id), asString(chunk.document_id ?? chunk.file_id));
  }
  const names: EntityIndex["names"] = [];
  for (const node of dataset.nodes) {
    const documents = new Set<string>();
    for (const chunkId of asStringArray(node.source_chunk_ids)) {
      const documentId = documentOfChunk.get(chunkId);
      if (documentId) documents.add(documentId);
    }
    if (!documents.size) continue;
    const spellings = new Set([asString(node.name), asString(node.normalized_name), ...asStringArray(node.aliases)].map(normalName));
    for (const name of spellings) {
      if (name) names.push({ name, documents });
    }
  }
  const index = { names };
  entityIndexes.set(dataset, index);
  return index;
}

/** The documents in which the graph found an entity the term names, under any spelling. */
export function documentsNaming(dataset: GraphDataset, term: string): Set<string> {
  const wanted = normalName(term);
  const found = new Set<string>();
  if (!wanted) return found;
  for (const { name, documents } of entityIndex(dataset).names) {
    const match =
      name === wanted ||
      (wanted.length >= MIN_CONTAINED_NAME && ` ${name} `.includes(` ${wanted} `)) ||
      (name.length >= MIN_CONTAINED_NAME + 1 && ` ${wanted} `.includes(` ${name} `));
    if (match) for (const documentId of documents) found.add(documentId);
  }
  return found;
}

function recordFilter(scope: QuestionScope | undefined): CatalogueFilter | null {
  const filter = scope?.filter;
  if (!filter) return null;
  const set =
    filter.organizations.length || filter.places.length || filter.samples.length || filter.fromYear != null || filter.toYear != null;
  if (!set) return null;
  return {
    organizations: filter.organizations,
    ...(filter.role ? { role: filter.role } : {}),
    places: filter.places,
    samples: filter.samples,
    ...(filter.fromYear != null ? { fromYear: filter.fromYear } : {}),
    ...(filter.toYear != null ? { toYear: filter.toYear } : {}),
  };
}

const ScreenSchema = z.object({ drop: z.array(z.number().int()) });

const SCREEN_SYSTEM = `You decide which documents of a collection cannot say anything on a question, from each document's catalogue card alone, so that only those are read in full. A document left out here is never read, so leaving out one that bears on the question loses its evidence for good, while keeping one that does not only costs a reading.

The question may be listed with its parts. Keep a document when its card suggests it may state anything on any part - its subject, products, places, groups, methods or findings - even in part, even for one place, group or time among several. When unsure, keep it. Leave out only documents whose cards show they are about something else entirely.

Return drop: the numbers of the documents to leave out; every other document is read.`;

/**
 * The candidates the reader model does not rule out from their cards; a batch
 * it cannot judge is kept whole. It names the documents to leave out, not
 * those to keep: keeping is the rule and leaving out the exception, and a
 * model asked for what to keep may answer the question instead - asked which
 * agency prepared the most reports, it kept only the reports of the agency
 * most frequent in each batch. It never thinks first: asked to, a model
 * that keeps whatever may bear on the question reasons most of it away -
 * Haiku kept a third of the candidates and lost two in five of those that
 * did bear on it.
 */
async function screen(
  question: string,
  cards: CatalogueCard[],
  aspects: readonly string[],
  signal?: AbortSignal,
): Promise<CatalogueCard[]> {
  const model = resolveReaderModel();
  if (!model || !cards.length) return cards;
  const gate = sharedGate();
  const tenant = Symbol(`screen:${question}`);
  const batches: CatalogueCard[][] = [];
  for (let start = 0; start < cards.length; start += SCREEN_BATCH) batches.push(cards.slice(start, start + SCREEN_BATCH));
  const kept = await Promise.all(
    batches.map(async (batch) => {
      const listing = batch
        .map((card, index) => `[${index + 1}] ${card.name}\n${(card.card ?? "(no card)").slice(0, SCREEN_CARD_CHARACTERS)}`)
        .join("\n\n");
      const release = await gate.acquire(tenant, signal);
      try {
        const timeout = AbortSignal.timeout(SCREEN_TIMEOUT_MS);
        const result = await generateText({
          model: model.languageModel,
          output: Output.object({ schema: ScreenSchema }),
          ...WITHOUT_REASONING,
          temperature: 0,
          maxOutputTokens: SCREEN_MAX_OUTPUT_TOKENS,
          abortSignal: signal ? AbortSignal.any([signal, timeout]) : timeout,
          instructions: SCREEN_SYSTEM,
          prompt: [
            `Question: ${question}`,
            aspects.length > 1 ? `Its parts:\n${aspects.map((aspect, index) => `${index + 1}. ${aspect}`).join("\n")}` : "",
            `Documents:\n\n${listing}`,
          ]
            .filter(Boolean)
            .join("\n\n"),
        });
        const dropped = new Set(result.output?.drop ?? []);
        return batch.filter((_card, index) => !dropped.has(index + 1));
      } catch (error) {
        signal?.throwIfAborted();
        console.warn(`Ask: a screening batch failed and is kept whole: ${errorMessage(error)}`);
        return batch;
      } finally {
        release();
      }
    }),
  );
  return kept.flat();
}

/**
 * The documents a question reads one by one, chosen in tiers; the given
 * documents when the caller names them is the caller's business, not this.
 */
export async function selectDocuments(args: {
  dataset: GraphDataset;
  question: string;
  words: string;
  scope?: QuestionScope;
  embedding: AskEmbedding | null;
  chunkIds?: ReadonlySet<string>;
  signal?: AbortSignal;
}): Promise<DocumentSelection> {
  const { dataset } = args;
  const all = { cards: catalogueCards(dataset) };
  const cardById = new Map(all.cards.map((card) => [card.documentId, card]));
  const total = all.cards.length;
  // 1. Records.
  const filter = recordFilter(args.scope);
  const byRecord = filter && documentRecords(dataset).size ? queryCatalogue(dataset, filter).matches.map((match) => match.card.documentId) : [];

  // 2. Entities the question names, where the graph found them.
  const byEntity = new Set<string>();
  const unselective = new Set<string>();
  for (const term of args.scope?.entities ?? []) {
    const documents = documentsNaming(dataset, term);
    const target = total > 8 && documents.size > total * SELECTIVE_SHARE ? unselective : byEntity;
    for (const documentId of documents) target.add(documentId);
  }

  // 3. Search: passages by words and meaning, and cards.
  const positionOf = new Map(all.cards.map((card, position) => [card.documentId, position]));
  const rankings: number[][] = [];
  const found = await searchPassages(dataset, {
    query: args.words,
    topK: SEARCH_PASSAGES,
    chunkIds: args.chunkIds,
    embedding: args.embedding,
    abortSignal: args.signal,
  });
  const byPassage: number[] = [];
  for (const passage of found.passages) {
    const position = positionOf.get(passage.documentId);
    if (position != null && !byPassage.includes(position)) byPassage.push(position);
  }
  rankings.push(byPassage);
  rankings.push(
    findDocuments(dataset, { query: args.words, limit: Number.MAX_SAFE_INTEGER }).cards.flatMap((card) => {
      const position = positionOf.get(card.documentId);
      return position == null ? [] : [position];
    }),
  );
  rankings.push([...unselective].flatMap((documentId) => {
    const position = positionOf.get(documentId);
    return position == null ? [] : [position];
  }));
  // A document filed more than once is ranked, screened and read once, as the first of its files.
  const ranked = distinctCards(dataset, fuseRankings(rankings, total).map((position) => all.cards[position]!));

  // 4. Screen the best search candidates not already chosen exactly. A copy
  // of a document chosen exactly holds its text, and is chosen with it.
  const exact = new Set([...byRecord, ...byEntity]);
  const { groupOf } = documentCopies(dataset);
  for (const documentId of [...exact]) for (const copy of groupOf.get(documentId)?.documentIds ?? []) exact.add(copy);
  const breadth = args.scope?.scope === "collection" || args.scope?.counts ? SCREENED_FOR_COLLECTION : SCREENED_FOR_SEVERAL;
  const candidates = ranked.filter((card) => !exact.has(card.documentId)).slice(0, breadth);
  const screened = await screen(args.question, candidates, args.scope?.aspects ?? [], args.signal);

  // Exact matches first, in search order, then the screened ones.
  const order = new Map(ranked.map((card, rank) => [card.documentId, rank]));
  const exactCards = [...exact]
    .flatMap((documentId) => {
      const card = cardById.get(documentId);
      return card ? [card] : [];
    })
    .sort((a, b) => (order.get(a.documentId) ?? total) - (order.get(b.documentId) ?? total));
  let cards = distinctCards(dataset, [...exactCards, ...screened]).slice(0, PER_DOCUMENT_MAX_DOCUMENTS);
  if (!cards.length) {
    // Nothing matched at all: read the best of the search rather than nothing.
    cards = ranked.slice(0, Math.min(breadth, PER_DOCUMENT_MAX_DOCUMENTS));
  }
  return {
    cards,
    exact,
    trace: {
      total,
      records: byRecord.length,
      entities: byEntity.size,
      searched: candidates.length,
      screened: screened.length,
      chosen: cards.length,
      exactIds: [...exact],
      candidateIds: candidates.map((card) => card.documentId),
      keptIds: screened.map((card) => card.documentId),
    },
  };
}

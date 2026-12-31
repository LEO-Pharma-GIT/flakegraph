import { tool } from "ai";
import { documentNameIndex, entityDocumentIndex } from "@/lib/evidence";
import { z } from "zod";
import type { GraphDataset } from "../protocol/schema";
import {
  EDGE_EVIDENCE_CHUNK_MAX,
  ENTITY_SOURCE_CHUNK_MAX,
  TOOL_DEFAULT_TOP_K,
  TOOL_DOCUMENT_QUOTE_DEFAULT,
  TOOL_DOCUMENT_QUOTE_MAX,
  TOOL_ENTITY_DESCRIPTION_CHAR_LIMIT,
  TOOL_MAX_TOP_K,
  PASSAGE_DEFAULT_TOP_K,
  TOOL_NEIGHBORHOOD_ENTITY_MAX,
  TOOL_NEIGHBORHOOD_RELATION_MAX,
  TOOL_RELATION_SEGMENT_CHAR_LIMIT,
} from "./constants";
import {
  citedDataResult,
  DataQueryError,
  DataValuesMissingError,
  FILTER_OPERATIONS,
  MEASURES,
  PERIODS,
  findDataColumns,
  graphDataTables,
  queryDataTable,
  renderDataResult,
} from "./data-tables";
import { runDataSql } from "./data-sql";
import { datedDocuments } from "./dated-documents";
import { askEmbeddingFor, prepareDense } from "./dense";
import { resolveAskEmbeddings } from "./embedding-model";
import { formatGraphSearch, hasGraphHit } from "./format";
import { graphSearch } from "./graph-search";
import { structuredObservation } from "./observations";
import { documentPassageCount, documentPassages, searchPassages, type PassageHit } from "./passages";
import { documentRecords, ORGANIZATION_ROLES, renderRecord } from "./card-record";
import { selectDocuments } from "./select-documents";
import {
  CATALOGUE_GROUPS,
  copiesOf,
  distinctCards,
  findDocuments,
  queryCatalogue,
  recordedRole,
  renderCards,
  renderCatalogueQuery,
} from "./catalogue";
import { spansDocuments, type QuestionScope } from "./question-scope";
import { FOLLOW_UP_CALL } from "./absence-check";
import {
  PER_DOCUMENT_CONTEXT_CHAR_LIMIT,
  PER_DOCUMENT_MAX_DOCUMENTS,
  PER_DOCUMENT_MAX_SECTIONS,
  PER_DOCUMENT_PASSAGES,
  PER_DOCUMENT_PASSAGES_PER_ASPECT,
  PER_DOCUMENT_WHOLE_SECTIONS,
  REREAD_PASSAGES,
  REREAD_CONTEXT_CHAR_LIMIT,
  SECTION_CANDIDATES,
  SECTION_MIN_SCORE,
  passagesShown,
  readEachDocument,
  renderFindings,
  studyFindings,
  type DocumentPassage,
  type PerDocumentSource,
} from "./per-document";
import {
  evidenceForDocument,
  evidenceForEntity,
  evidenceForRelation,
  listGraphDocuments,
  neighborhood,
  searchCommunities,
  searchEntities,
  searchEvidence,
  searchRelations,
} from "./retrieve";
import { intersectIds, scopeDataset, scopedChunkIds, scopedDocumentIds } from "./scope";
import type { AskScope, QueryMode, QueryRetrievalPlan, SearchProgressUpdate } from "./types";

/**
 * What the agent learned about the question before searching (question-scope.ts),
 * filled in on its first step and read by the tools that need it.
 */
export interface AskQuestionContext {
  /** The question as the user asked it. */
  asked?: string;
  scope?: QuestionScope;
}

export interface AskToolSession {
  dataset: GraphDataset;
  question?: AskQuestionContext;
  scope?: AskScope;
  preferredMode?: QueryMode;
  defaultTopK?: number;
  onProgress?: (update: SearchProgressUpdate) => void;
  /** The question's request: model calls made outside a tool call end with it. */
  signal?: AbortSignal;
}

const topKSchema = z.number().int().min(1).max(TOOL_MAX_TOP_K).optional();
const modeSchema = z.enum(["local", "global", "hybrid", "drift"]).optional();

export const ASK_TOOL_NAMES = [
  "searchPassages",
  "findDocuments",
  "countDocuments",
  "readEachDocument",
  "searchGraph",
  "searchEntities",
  "searchCommunities",
  "searchRelations",
  "searchEvidence",
  "getNeighborhood",
  "listDocuments",
  "findDataColumns",
  "queryDataTable",
  "sqlDataTables",
  "readDocumentEvidence",
  "getEntityEvidence",
  "getRelationEvidence",
] as const;

export function createAskTools(input: AskToolSession) {
  const session = { ...input, dataset: scopeDataset(input.dataset, input.scope) };
  // Passages are searched in the graph as loaded, whose index is built once
  // and kept, and narrowed to the scope by id: a scoped copy would rebuild
  // the index for every question and lose the chunks' section headings.
  const embedding = askEmbeddingFor(input.dataset, resolveAskEmbeddings());
  prepareDense(input.dataset, embedding);
  const allowedChunkIds = scopedChunkIds(input.dataset, input.scope);
  const documentScope = (documentIds: string[] | undefined) => {
    const available = listGraphDocuments(session.dataset);
    const availableIds = new Set(available.map((document) => document.id));
    // A model often passes what a passage or card calls a document - its name,
    // alone or with its folder or id - where the id belongs.
    documentIds = documentIds?.map((given) => {
      if (availableIds.has(given)) return given;
      const meant = available.filter(
        (document) => given === document.title || given.endsWith(`/${document.title}`) || given.includes(document.id) || (given.length >= 16 && document.id.includes(given)),
      );
      return meant.length === 1 ? meant[0]!.id : given;
    });
    const unknownDocumentIds = (documentIds ?? []).filter((id) => !availableIds.has(id));
    // An id the graph does not hold, beside ones it does, is passed over: a
    // model that misremembers one id still reads the documents it named right.
    if (unknownDocumentIds.length > 0 && unknownDocumentIds.length === documentIds?.length) {
      return { mismatch: { requestedDocumentIds: documentIds, unknownDocumentIds, availableDocuments: available } };
    }
    documentIds = documentIds?.filter((id) => availableIds.has(id));
    // An empty list from the model means no restriction, as an omitted one does.
    const merged = intersectIds(documentIds?.length ? documentIds : undefined, session.scope?.documentIds);
    if (documentIds?.length && session.scope?.documentIds?.length && (!merged || merged.length === 0)) {
      return { mismatch: { requestedDocumentIds: documentIds, scopedDocumentIds: session.scope.documentIds, availableDocuments: available } };
    }
    return { documentIds: merged };
  };
  // The data files' tables travel beside the graph as loaded, not its scoped
  // copy, so the asker's scope narrows them by the documents it leaves.
  const data = graphDataTables(input.dataset);
  const dataScopeIds = data ? scopedDocumentIds(input.dataset, input.scope) : undefined;
  const dataScope = (documentIds: string[] | undefined) => {
    const scoped = documentScope(documentIds);
    if (scoped.mismatch || !dataScopeIds) return scoped;
    const allowed = new Set(dataScopeIds);
    return { documentIds: (scoped.documentIds ?? dataScopeIds).filter((id) => allowed.has(id)) };
  };
  // A query searchGraph is asked again in this question is not planned again.
  const plans = new Map<string, Promise<QueryRetrievalPlan>>();
  const documentNames = documentNameIndex(session.dataset.documents);
  const records = documentRecords(session.dataset);
  const entityDocuments = entityDocumentIndex(session.dataset);
  // A citation names its document by file; one quoting an entity's own
  // description, which no single quote grounds, names the document the
  // entity was extracted from.
  const named = <T extends { documentId: string; entityId?: string | null }>(
    citation: T,
  ): T & { documentName?: string } => {
    const documentId =
      citation.documentId || (citation.entityId ? (entityDocuments.get(citation.entityId) ?? "") : "");
    const documentName = documentNames.get(documentId);
    return { ...citation, documentId, ...(documentName ? { documentName } : {}) };
  };
  return {
    searchPassages: tool({
      description: `Search the documents' own text - every passage, tables and charts included - by its words and its meaning.

Use this first for any factual question: exact facts, numbers, percentages, dates, names, definitions, quotes, or anything a document states. It reads the source passages themselves, which the other tools only summarise. Pass documentIds from listDocuments to search within named documents, and expand: true to read the text around each passage. Search again with other words before concluding a fact is not in the graph. Cite what it returns by document.`,
      inputSchema: z.object({
        query: z.string().min(1).describe("What to find, in the words a document would use: names, numbers, terms."),
        documentIds: z.array(z.string().min(1)).optional(),
        topK: topKSchema,
        expand: z.boolean().optional().describe("Add the end of the previous passage and the start of the next one."),
      }),
      execute: async ({ query, documentIds, topK, expand }, options) => {
        session.onProgress?.({ phase: "searching_evidence", message: "Searching passages", detail: query });
        const scoped = documentScope(documentIds);
        if (scoped.mismatch) {
          return structuredObservation("GRAPH_DOCUMENT_SCOPE_MISMATCH", scoped.mismatch);
        }
        if (input.dataset.chunks.length === 0) {
          // A graph built without its documents' text has nothing to search
          // here; saying so sends the model to the graph instead of on to an
          // answer that the graph does not hold what it does.
          return structuredObservation("GRAPH_EMPTY_RESULT", {
            query,
            tool: "searchPassages",
            reason: "This graph holds no document passages. Search its entities, relations and quotes with searchGraph or searchEvidence instead.",
          });
        }
        const result = await searchPassages(input.dataset, {
          query,
          topK: topK ?? PASSAGE_DEFAULT_TOP_K,
          expand: expand ?? false,
          documentIds: scoped.documentIds,
          chunkIds: allowedChunkIds,
          embedding,
          abortSignal: options?.abortSignal,
        });
        if (result.passages.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { query, tool: "searchPassages" });
        }
        return {
          retrieval: result.retrieval,
          passages: result.passages.map((passage) => ({
            chunkId: passage.chunkId,
            documentId: passage.documentId,
            documentName: passage.documentName,
            pageNumber: passage.pageNumber,
            sectionPath: passage.sectionPath,
            text: passage.text,
            contains: passage.contains,
            method: passage.method,
          })),
        };
      },
    }),
    findDocuments: tool({
      description: `List the graph's documents with their catalogue cards: each one's title, type, subject, period, places, organizations, topics, method and key findings.

Use it for questions about the documents themselves - which of them cover something, how many did something, what each one is - and to see which documents a question spanning several of them should read. Omit query to list every document; pass query to rank cards by its words.`,
      inputSchema: z.object({
        query: z.string().optional().describe("Words to rank the cards by; omit to list every document."),
        documentIds: z.array(z.string().min(1)).optional(),
        limit: z.number().int().min(1).max(80).optional(),
      }),
      execute: async ({ query, documentIds, limit }) => {
        session.onProgress?.({ phase: "searching_evidence", message: "Reading the document catalogue", detail: query });
        const scoped = documentScope(documentIds);
        if (scoped.mismatch) {
          return structuredObservation("GRAPH_DOCUMENT_SCOPE_MISMATCH", scoped.mismatch);
        }
        const result = findDocuments(session.dataset, { query, documentIds: scoped.documentIds, limit });
        if (result.cards.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { query, tool: "findDocuments" });
        }
        return { text: renderCards(result), documentIds: result.cards.map((card) => card.documentId) };
      },
    }),
    countDocuments: tool({
      description: `Filter and count the graph's documents by the typed fields of their catalogue cards: who prepared each one (author) and for whom (commissioner), which organizations it discusses (subject) or cites (source), the places it covers, the year it is dated and where that date comes from, the groups it sampled, its type.

Use it whenever a question counts, lists or ranks documents by such a field - how many reports an agency prepared, which date from a year, which cover a market or surveyed a group, which agency prepared the most - and give the number it returns, naming the documents. Group by a field to count per value; a grouped count covers every matching document, and spellings of one organization are counted together, each shown. An organization only cited as a source did not prepare the document; the client a document was made for is its commissioner, not its author. A date is stated in the document, or taken from its file name or a wave or period label; pass statedDate when the question asks for a date the document itself gives. Read the matching documents with readEachDocument when the question also asks what they found.`,
      inputSchema: z.object({
        organizations: z.array(z.string().min(1)).max(10).optional().describe("Any of these organizations."),
        role: z.enum(ORGANIZATION_ROLES).optional().describe("The part the organization plays in the document."),
        places: z.array(z.string().min(1)).max(10).optional().describe("Any of these countries, regions or markets."),
        fromYear: z.number().int().optional(),
        toYear: z.number().int().optional(),
        statedDate: z
          .boolean()
          .optional()
          .describe("Only documents whose date the document itself states, not one taken from its file name or a wave or period label."),
        samples: z.array(z.string().min(1)).max(10).optional().describe("A sampled group holding any of these words, such as growers or patients."),
        documentType: z.string().optional(),
        text: z.string().optional().describe("Words the document's name or card must match."),
        groupBy: z.enum(CATALOGUE_GROUPS).optional().describe("Count the matching documents per value of this field."),
        documentIds: z.array(z.string().min(1)).optional(),
      }),
      execute: async ({ groupBy, documentIds, ...filter }) => {
        session.onProgress?.({ phase: "searching_evidence", message: "Counting documents in the catalogue", detail: groupBy });
        const scoped = documentScope(documentIds);
        if (scoped.mismatch) {
          return structuredObservation("GRAPH_DOCUMENT_SCOPE_MISMATCH", scoped.mismatch);
        }
        const result = queryCatalogue(session.dataset, { ...filter, documentIds: scoped.documentIds }, groupBy);
        return {
          text: renderCatalogueQuery(result, groupBy),
          documentIds: result.matches.map((match) => match.card.documentId),
        };
      },
    }),
    readEachDocument: tool({
      description: `Read several documents one by one for the same question, in parallel, and get what each says on it - or that it says nothing.

Use it whenever the answer spans documents: comparing them, listing or counting the ones that found or did something, or "which/all/every" questions. One search across all documents favours a few of them; this reads each separately. Pass documentIds from findDocuments or searchPassages, or omit them to read the documents whose cards and passages best match the question (up to ${PER_DOCUMENT_MAX_DOCUMENTS}). Read the whole set in one call - never split it into batches - and follow up only on the documents it could not read. Your answer must then account for every document that bears on the question.`,
      inputSchema: z.object({
        question: z
          .string()
          .min(1)
          .describe(
            "The question each document is read for, as the user asked it: copy its rules - what counts, what is included or left out, which dates, places or groups - word for word, never restated. The reader also sees the user's own question, and its words decide.",
          ),
        query: z.string().optional().describe("Words to find each document's relevant passages; defaults to the question."),
        documentIds: z.array(z.string().min(1)).max(PER_DOCUMENT_MAX_DOCUMENTS).optional(),
      }),
      execute: async ({ question: worded, query, documentIds }, options) => {
        const question = readingQuestion(session.question?.asked, worded);
        const named = documentScope(documentIds);
        // A question that spans documents is read from the pipeline's own
        // selection before the model has seen any id: ones it made up are
        // passed over, where refusing the call leaves the question unread.
        const scoped =
          named.mismatch && session.question?.scope && spansDocuments(session.question.scope) ? documentScope(undefined) : named;
        if (scoped.mismatch) {
          return structuredObservation("GRAPH_DOCUMENT_SCOPE_MISMATCH", scoped.mismatch);
        }
        const words = query?.trim() || readingWords(session.question?.asked, worded);
        // A question that spans documents always gets the pipeline's own
        // selection. Documents the model names are read too, first, but never
        // instead: a model that picks a few from the catalogue would otherwise
        // decide alone which studies the answer can draw on. Only a scope the
        // asker set (a perspective, chosen documents) limits what is read.
        const picked = scoped.documentIds?.length
          ? findDocuments(session.dataset, { documentIds: scoped.documentIds, limit: PER_DOCUMENT_MAX_DOCUMENTS }).cards
          : [];
        const askerScoped = Boolean(session.scope?.documentIds?.length);
        // A call the agent makes itself, for documents an answer gave up on
        // without reading (absence-check.ts), reads those and no others: the
        // question's own selection, if it has one, was read already.
        const followUp = Boolean(options?.toolCallId?.startsWith(FOLLOW_UP_CALL)) && picked.length > 0;
        // Naming several documents is the model's own word that the question spans them, whatever it was classified as.
        const spans = session.question?.scope ? spansDocuments(session.question.scope) || picked.length > 1 : !picked.length;
        const selection =
          !askerScoped && !followUp && (spans || !picked.length)
            ? await selectDocuments({
                dataset: session.dataset,
                question,
                words,
                scope: session.question?.scope,
                embedding,
                chunkIds: allowedChunkIds,
                signal: options?.abortSignal,
              })
            : null;
        // Chosen by the model alone, they may miss the source the question describes by its date.
        const dated =
          selection || askerScoped || followUp
            ? []
            : await datedDocuments(input.dataset, session.question?.asked ?? question, picked.map((card) => card.documentId), {
                query: words,
                available: new Set(listGraphDocuments(session.dataset).map((document) => document.id)),
                chunkIds: allowedChunkIds,
                embedding,
                abortSignal: options?.abortSignal,
              });
        const ofItsDate = dated.length ? findDocuments(session.dataset, { documentIds: dated, limit: dated.length }).cards : [];
        const seenCards = new Set<string>();
        // A document filed more than once is read once, from the first of its files chosen.
        const chosen = distinctCards(
          session.dataset,
          [...picked, ...ofItsDate, ...(selection?.cards ?? [])].filter((card) => !seenCards.has(card.documentId) && Boolean(seenCards.add(card.documentId))),
        ).slice(0, PER_DOCUMENT_MAX_DOCUMENTS);
        if (chosen.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { question, tool: "readEachDocument" });
        }
        session.onProgress?.({
          phase: "searching_evidence",
          message: `Reading ${chosen.length} documents one by one`,
          detail: question,
        });
        const aspects = session.question?.scope?.aspects ?? [];
        // The question worded as documents may word it: a passage in other words than the question's is still found.
        const phrasings = session.question?.scope?.phrasings ?? [];
        // A document is read with its best passages for the question as a whole
        // and for each of its parts, so a part the whole question's words miss
        // still reaches the reader.
        const toPassage = (passage: PassageHit): DocumentPassage => ({ page: passage.pageNumber ?? 0, sectionPath: passage.sectionPath, text: passage.text });
        const sourceFor = async (card: (typeof chosen)[number], deep: boolean): Promise<PerDocumentSource> => {
          const search = (query: string, topK: number) =>
            searchPassages(input.dataset, {
              query,
              topK,
              documentIds: [card.documentId],
              chunkIds: allowedChunkIds,
              embedding,
              abortSignal: options?.abortSignal,
            });
          const perAspect = deep ? PER_DOCUMENT_PASSAGES_PER_ASPECT * 2 : PER_DOCUMENT_PASSAGES_PER_ASPECT;
          const results = await Promise.all([
            search(words, deep ? REREAD_PASSAGES : PER_DOCUMENT_PASSAGES),
            ...(aspects.length > 1 ? aspects.map((aspect) => search(aspect, perAspect)) : []),
            ...phrasings.map((phrasing) => search(phrasing, perAspect)),
          ]);
          const seen = new Set<string>();
          // Taken in turn from each search, so a part's best passage is within
          // the reading's room whatever the others found.
          const ranked = Array.from({ length: Math.max(0, ...results.map((result) => result.passages.length)) }, (_, rank) =>
            results.flatMap((result) => result.passages[rank] ?? []),
          ).flat();
          const kept = ranked.filter((passage) => !seen.has(passage.chunkId) && Boolean(seen.add(passage.chunkId)));
          const source: PerDocumentSource = {
            documentId: card.documentId,
            documentName: card.name,
            card: card.card,
            group: card.folder,
            record: records.get(card.documentId) ? renderRecord(records.get(card.documentId)!) : null,
            passages: kept.map(toPassage),
            ...(deep ? { contextLimit: REREAD_CONTEXT_CHAR_LIMIT } : {}),
          };
          // What the reading had no room for is still to be read.
          const held = passagesShown(source);
          const shown = new Set(kept.slice(0, held).map((passage) => passage.chunkId));
          return { ...source, ...(deep ? {} : { moreSections: (whole: boolean) => sectionsFor(card.documentId, shown, kept.slice(held), whole) }) };
        };
        // A document whose first reading bears on the question, with more
        // passages bearing on it than that reading held, is read in further
        // sections: the passages the reranker
        // scores as bearing on the question or a part of it, beyond those
        // already read, in the document's order, packed one reading's worth to
        // a section. Without a reranker there is no score to say which bear on
        // it, and only what the first reading had no room for is read further.
        // One of the few documents a question rests on is read whole instead:
        // its best-scored passages first, then the rest, as far as they fit.
        const sectionsFor = async (documentId: string, alreadyRead: Set<string>, unread: PassageHit[], whole: boolean): Promise<DocumentPassage[][]> => {
          if (documentPassageCount(input.dataset, documentId) <= alreadyRead.size) {
            return [];
          }
          const found = await Promise.all(
            [words, ...(aspects.length > 1 ? aspects : []), ...phrasings].map((query) =>
              searchPassages(input.dataset, {
                query,
                topK: SECTION_CANDIDATES,
                ...(whole ? {} : { minScore: SECTION_MIN_SCORE }),
                documentIds: [documentId],
                chunkIds: allowedChunkIds,
                embedding,
                abortSignal: options?.abortSignal,
              }),
            ),
          );
          const most = whole ? PER_DOCUMENT_WHOLE_SECTIONS : PER_DOCUMENT_MAX_SECTIONS;
          if (!whole && !found.some((result) => result.reranked)) {
            // Without a score to say which others bear on it, what the first reading had no room for is read.
            return packSections(unread.map(toPassage));
          }
          // The best-scored passages that fit the sections, each at its best score over the searches, read in the document's order.
          const best = new Map<string, PassageHit>();
          for (const passage of found.filter((result) => result.reranked).flatMap((result) => result.passages)) {
            if (alreadyRead.has(passage.chunkId)) continue;
            const seen = best.get(passage.chunkId);
            if (!seen || (passage.relevance ?? 0) > (seen.relevance ?? 0)) best.set(passage.chunkId, passage);
          }
          const further = [...best.values()].sort((left, right) => (right.relevance ?? 0) - (left.relevance ?? 0));
          if (whole) {
            further.push(...documentPassages(input.dataset, documentId, allowedChunkIds).filter((passage) => !alreadyRead.has(passage.chunkId) && !best.has(passage.chunkId)));
          }
          let room = (most - 1) * (PER_DOCUMENT_CONTEXT_CHAR_LIMIT - SECTION_HEADER_ROOM);
          const kept = further.filter((passage) => (room -= passage.text.length + 16) >= 0);
          return packSections(
            kept
              .sort((left, right) => (left.pageNumber ?? 0) - (right.pageNumber ?? 0))
              .map(toPassage),
            most,
          );
        };
        // Each document is read as soon as its own passages are found; its
        // searches are reranked together with the other documents' (passage-rerank.ts).
        const sources = chosen.map((card) => sourceFor(card, false));
        const readOptions = {
          signal: options?.abortSignal,
          assumptions: session.question?.scope?.assumptions ?? [],
          aspects,
          // Few enough documents named by the agent are the ones the question is about.
          named: new Set(picked.length <= NAMED_FEW ? picked.map((card) => card.documentId) : []),
          onProgress: (done: number, total: number) =>
            session.onProgress?.({ phase: "searching_evidence", message: `Read ${done} of ${total} documents`, detail: question }),
        };
        const findings = await readEachDocument(question, sources, readOptions);
        // A document chosen because it matches the question exactly - its record
        // or an entity the question names - that comes back silent is read once
        // more, with much more of it, before it is set aside.
        const silentExact = findings.flatMap((finding, index) =>
          !finding.relevant && !finding.failure && selection?.exact.has(finding.documentId) ? [index] : [],
        );
        let reread = 0;
        if (silentExact.length) {
          const second = await readEachDocument(question, silentExact.map((index) => sourceFor(chosen[index]!, true)), readOptions);
          second.forEach((finding, position) => {
            if (finding.relevant) {
              findings[silentExact[position]!] = finding;
              reread += 1;
            }
          });
        }
        // Each reading names the document's other files, so the answer counts it once and may cite either.
        const copies = copiesOf(session.dataset, chosen.map((card) => card.documentId));
        findings.forEach((finding, index) => {
          const copy = copies.get(finding.documentId);
          if (copy) {
            findings[index] = {
              ...finding,
              copies: {
                files: copy.cards.map((card) => ({ documentId: card.documentId, name: card.name, folder: card.folder })),
                differingLines: copy.differingLines,
              },
            };
          }
        });
        const recorded = session.question?.scope ? recordedRole(session.dataset, session.question.scope.filter) : null;
        const read = renderFindings(findings, selection ? selection.trace.total : undefined, {
          aspects: session.question?.scope?.aspects ?? [],
          counts: session.question?.scope?.counts ?? false,
          combines: session.question?.scope?.scope === "several_documents" && !session.question.scope.counts,
        });
        return {
          text: recorded ? `${recorded}\n\n${read}` : read,
          ...(selection ? { selection: selection.trace } : {}),
          reread: { silentExact: silentExact.length, recovered: reread },
          // Readings the reader called silent although it listed facts, and readings kept although they broke off, for diagnosis.
          silentWithFacts: findings.filter((finding) => finding.silentWithFacts).length,
          salvaged: findings.filter((finding) => finding.salvaged).length,
          // Documents read in more than one section, and how many readings that took.
          sectioned: {
            documents: findings.filter((finding) => finding.sections).length,
            readings: findings.reduce((sum, finding) => sum + (finding.sections?.read ?? 0), 0),
          },
          // The pages each document was read from, for diagnosis: whether a missed fact was overlooked or never shown.
          pagesShown: Object.fromEntries(findings.map((finding) => [finding.documentId, finding.pagesShown ?? []])),
          // Why each unread document could not be read, for diagnosis; the model reads only the text.
          unread: findings.flatMap((finding) => (finding.failure ? [{ documentId: finding.documentId, reason: finding.failure.slice(0, 300) }] : [])),
          documentIds: findings.filter((finding) => finding.relevant).map((finding) => finding.documentId),
          // Every document read, bearing on the question or not: what an answer may say it found nothing in.
          readDocumentIds: findings.map((finding) => finding.documentId),
          // Added to the answer after it is written; the model reads only the text.
          studies: studyFindings(findings),
        };
      },
    }),
    searchGraph: tool({
      description: `Search this knowledge graph at the right retrieval level.

Choose mode deliberately:
- local: named entities, relationships, definitions, or "in document X, what is the relationship between A and B?"
- global: themes, summaries, cross-document patterns (community reports)
- hybrid: comparisons that need both entities and themes
- drift: multi-hop exploratory questions (how ideas evolve or influence each other)

If the user names a document, pass its exact document id from listDocuments. Omit mode when unsure; the planner will pick one. Never invent entities that tools do not return. For an exact fact, number or quote, searchPassages reads the documents' text itself.`,
      inputSchema: z.object({
        query: z.string().min(1),
        mode: modeSchema.describe(
          "Graph retrieval route. Use local for specific named entities/relationships, global for broad themes/summaries, hybrid for comparisons needing entity and theme context, and drift for exploratory evolution/influence questions. Omit when uncertain.",
        ),
        documentIds: z.array(z.string().min(1)).optional(),
        rerank: z.boolean().optional(),
        communityLevel: z.number().int().min(0).max(4).optional(),
        topK: topKSchema,
      }),
      execute: async ({ query, mode, documentIds, rerank, communityLevel, topK }, options) => {
        if (session.dataset.nodes.length === 0) {
          return structuredObservation("GRAPH_HAS_NO_ENTITIES", {
            message: "This graph has no entities to search.",
          });
        }
        const scoped = documentScope(documentIds);
        if (scoped.mismatch) {
          return structuredObservation("GRAPH_DOCUMENT_SCOPE_MISMATCH", scoped.mismatch);
        }
        const mergedDocumentIds = scoped.documentIds;
        const result = await graphSearch(session.dataset, {
          query,
          mode: (mode ?? session.preferredMode) as QueryMode | undefined,
          topK: topK ?? session.defaultTopK ?? TOOL_DEFAULT_TOP_K,
          scope: { ...session.scope, documentIds: mergedDocumentIds },
          documentIds: mergedDocumentIds,
          rerank: rerank ?? false,
          communityLevel,
          onProgress: session.onProgress,
          abortSignal: options?.abortSignal ?? session.signal,
          plans,
        });
        if (!hasGraphHit(result)) {
          return structuredObservation("GRAPH_EMPTY_RESULT", {
            query,
            mode: result.mode,
            searchedDocumentIds: mergedDocumentIds ?? listGraphDocuments(session.dataset).map((document) => document.id),
          });
        }
        const formatted = formatGraphSearch(result);
        const entityIds = [...new Set([...result.entities, ...result.contributingEntities].map((entity) => entity.id))];
        return {
          mode: result.mode,
          plan: result.plan,
          text: formatted.text,
          entityIds: formatted.entityIds,
          relationIds: formatted.relationIds,
          communityIds: formatted.communityIds,
          citations: formatted.citations.map(named),
          counts: {
            entities: entityIds.length,
            contributingEntities: result.contributingEntities.length,
            relations: result.relations.length,
            communities: result.communities.length,
            evidence: result.evidence.length,
          },
        };
      },
    }),
    searchEntities: tool({
      description: "Look up specific named entities (people, organizations, techniques, places) and their descriptions.",
      inputSchema: z.object({
        query: z.string().min(1),
        topK: topKSchema,
      }),
      execute: async ({ query, topK }) => {
        session.onProgress?.({ phase: "searching_entities", message: "Searching entities", detail: query });
        const hits = searchEntities(session.dataset, query, topK ?? session.defaultTopK ?? TOOL_DEFAULT_TOP_K);
        if (hits.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { query, tool: "searchEntities" });
        }
        return {
          entities: hits.map((hit) => ({
            id: hit.id,
            name: hit.name,
            type: hit.type,
            description: hit.description,
          })),
        };
      },
    }),
    searchCommunities: tool({
      description: "Search community reports for themes, summaries, and clusters. Use for global / thematic questions.",
      inputSchema: z.object({
        query: z.string().min(1),
        topK: topKSchema,
        communityLevel: z.number().int().min(0).max(4).optional(),
      }),
      execute: async ({ query, topK, communityLevel }) => {
        session.onProgress?.({
          phase: "searching_communities",
          message: "Searching communities",
          detail: query,
        });
        const hits = searchCommunities(session.dataset, query, topK ?? 8, { level: communityLevel ?? 0 });
        if (hits.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { query, tool: "searchCommunities" });
        }
        return {
          communities: hits.map((hit) => ({
            id: hit.id,
            title: hit.title,
            summary: hit.summary,
            members: hit.memberIds.length,
            rating: hit.rating,
            level: hit.level,
            findings: hit.findings.slice(0, 5),
          })),
        };
      },
    }),
    searchRelations: tool({
      description: "Search typed relationships between entities (developed_by, taught_at, part_of, and similar).",
      inputSchema: z.object({
        query: z.string().min(1),
        topK: topKSchema,
      }),
      execute: async ({ query, topK }) => {
        session.onProgress?.({
          phase: "searching_relations",
          message: "Searching relations",
          detail: query,
        });
        const hits = searchRelations(session.dataset, query, topK ?? 20);
        if (hits.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { query, tool: "searchRelations" });
        }
        return {
          relations: hits.map((hit) => ({
            id: hit.id,
            source: hit.sourceName,
            target: hit.targetName,
            type: hit.relationType,
            description: hit.description,
            ...(hit.claimed ? { claimed: true } : {}),
          })),
        };
      },
    }),
    searchEvidence: tool({
      description: "Search the quotes that ground the graph's entities and relations. For what a document says - facts, numbers, tables, with page and section - prefer searchPassages.",
      inputSchema: z.object({
        query: z.string().min(1),
        topK: topKSchema,
      }),
      execute: async ({ query, topK }) => {
        session.onProgress?.({
          phase: "searching_evidence",
          message: "Searching evidence",
          detail: query,
        });
        const hits = searchEvidence(session.dataset, query, topK ?? session.defaultTopK ?? TOOL_DEFAULT_TOP_K);
        if (hits.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { query, tool: "searchEvidence" });
        }
        return {
          citations: hits.map((hit) =>
            named({
              quote: hit.quote,
              documentId: hit.documentId,
              entityId: hit.entityId,
              entityName: hit.entityName,
            }),
          ),
        };
      },
    }),
    getNeighborhood: tool({
      description: "Expand 1-3 hops around a known entity id to inspect its local subgraph.",
      inputSchema: z.object({
        entityId: z.string().min(1),
        hops: z.number().int().min(1).max(3).optional(),
      }),
      execute: async ({ entityId, hops }) => {
        const exists = session.dataset.nodes.some((node) => String(node.id ?? "") === entityId);
        if (!exists) {
          return structuredObservation("UNKNOWN_ENTITY", { entityId });
        }
        const result = neighborhood(session.dataset, entityId, hops ?? 1);
        // Three hops from a hub reach most of a graph: keep the strongest
        // relations and the entities they join, and say how much is left out.
        const relations = result.relations
          .toSorted((left, right) => right.weight - left.weight)
          .slice(0, TOOL_NEIGHBORHOOD_RELATION_MAX);
        const joined = new Set(relations.flatMap((relation) => [relation.sourceId, relation.targetId]));
        const entities = result.entities
          .filter((entity) => entity.id === entityId || joined.has(entity.id))
          .toSorted((left, right) => right.score - left.score)
          .slice(0, TOOL_NEIGHBORHOOD_ENTITY_MAX);
        return {
          entities: entities.map((entity) => ({
            id: entity.id,
            name: entity.name,
            type: entity.type,
            description: entity.description.slice(0, TOOL_ENTITY_DESCRIPTION_CHAR_LIMIT),
          })),
          relations: relations.map((relation) => ({
            id: relation.id,
            source: relation.sourceName,
            target: relation.targetName,
            type: relation.relationType,
            description: relation.description.slice(0, TOOL_RELATION_SEGMENT_CHAR_LIMIT),
            ...(relation.claimed ? { claimed: true } : {}),
          })),
          leftOut: {
            entities: result.entities.length - entities.length,
            relations: result.relations.length - relations.length,
          },
        };
      },
    }),
    listDocuments: tool({
      description: `List every document in this graph with quote counts.

Use this as the first action when the user refers to "the file", a document name, or an attachment without giving an exact document id. Then pass that id to searchGraph via documentIds, or read ordered quotes with readDocumentEvidence.`,
      inputSchema: z.object({}),
      execute: async () => {
        const documents = listGraphDocuments(session.dataset);
        const copies = copiesOf(session.dataset, documents.map((document) => document.id));
        const distinct = distinctCards(session.dataset, documents.map((document) => ({ documentId: document.id }))).length;
        return {
          documents: documents.map((document) => ({
            id: document.id,
            title: document.title,
            path: document.path,
            quoteCount: document.quoteCount,
            graphAvailable: true,
            // The other files of a document filed more than once.
            ...(copies.has(document.id) ? { sameTextAs: copies.get(document.id)!.cards.map((card) => card.documentId) } : {}),
          })),
          ...(distinct < documents.length
            ? {
                distinctDocuments: distinct,
                copies: `${documents.length - distinct === 1 ? "One document is a copy" : `${documents.length - distinct} documents are copies`} of another - the same text filed again, listed with sameTextAs. A copy is one document: count it once, and cite it from either file.`,
              }
            : {}),
        };
      },
    }),
    findDataColumns: tool({
      description: `Find the columns of the graph's data tables - spreadsheets and CSV files kept as data: one row per respondent, sample or record, one column per variable - that a question is about.

Each column comes with its table id, role (dimension, flag, measure, weight, identifier, text), label, the question it answers, its codes and labels or its range, under its table's heading. A code's label holds only in its own table: never decode one table's codes with another's labels. Use it before queryDataTable, and whenever a question asks for a share, count, average or comparison across respondents or records that a data file can answer. Search with the words the question uses; when the question names a file, pass its documentIds, and pass tableId to list a table's columns.`,
      inputSchema: z.object({
        query: z.string().optional().describe("Words for what the columns hold, such as 'prescribe oral JAK' or 'country'."),
        tableId: z.string().optional().describe("Only this table's columns (an id or name findDataColumns returned)."),
        documentIds: z.array(z.string().min(1)).optional(),
        limit: z.number().int().min(1).max(80).optional(),
      }),
      execute: async ({ query, tableId, documentIds, limit }) => {
        session.onProgress?.({ phase: "searching_evidence", message: "Looking up data table columns", detail: query });
        if (!data) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { tool: "findDataColumns", reason: "This graph holds no data tables." });
        }
        const scoped = dataScope(documentIds);
        if (scoped.mismatch) {
          return structuredObservation("GRAPH_DOCUMENT_SCOPE_MISMATCH", scoped.mismatch);
        }
        const result = findDataColumns(data, { query, tableId, documentIds: scoped.documentIds, limit });
        if (result.tables.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { query, tool: "findDataColumns" });
        }
        return {
          text: result.text,
          documentIds: result.tables.map((table) => table.documentId),
          // The documents of each table's study or subject, which an answer that finds no figure in the table should read.
          linkedDocumentIds: [...new Set(result.tables.flatMap((table) => data.links.documents.get(table.id) ?? []))].filter(
            (id) => !dataScopeIds || dataScopeIds.includes(id),
          ),
        };
      },
    }),
    queryDataTable: tool({
      description: `Compute a number from a data table's values: a count of rows, the share of rows with a value, a mean, median, sum, minimum or maximum (the earliest or latest of a date column), or a column's distribution - over rows that pass filters, and per group when grouped.

Name the table and columns exactly as findDataColumns returned them; give values as codes or their labels. When the table lists named measures, pass one as use to run it, adding filters or groups as the question needs. A share counts the values you give among the rows that answered the column; a ticked option recorded only as 1 or blank (no 0s) is a share of those asked its question - the rows that ticked any of its options (base asked) - or, an option alone, of every row. Leave base out unless the question names one. The result says which base it used and how many rows had no value; when some rows of a group were not asked or skipped, it gives each share over the rows that answered and over all the group's rows - report both. Rows are weighted by the table's weight column when it has one. Group a date column by period (year, quarter, month, week, day) and a numeric measure by bins; filter dates with between and ISO dates ("2024-03"). Report the result with its base (n) and what was counted, as the tool states it; several columns at once compare the options of one question. A refused call's message shows a valid call for the table: correct yours and run it again.`,
      inputSchema: z.object({
        table: z.string().min(1).describe("The table's id or name, as findDataColumns gives it - not a description of what to compute."),
        use: z.string().optional().describe("A named measure the table lists, run with any filters and groups you add."),
        measure: z.enum(MEASURES).optional().describe("What to compute; omit when you use a named measure. Without either, rows are counted."),
        columns: z.array(z.string().min(1)).max(40).optional().describe("The columns measured; each gets its own result."),
        values: z.array(z.union([z.string(), z.number()])).max(40).optional().describe("For a share: the codes or labels that count."),
        filters: z
          .array(
            z.object({
              column: z.string().min(1),
              op: z.enum(FILTER_OPERATIONS),
              values: z.array(z.union([z.string(), z.number()])).max(60).optional(),
              min: z.union([z.number(), z.string()]).optional().describe("For between: a number, or an ISO date for a date column."),
              max: z.union([z.number(), z.string()]).optional(),
            }),
          )
          .max(8)
          .optional(),
        groupBy: z.array(z.string().min(1)).max(2).optional().describe("Up to two columns to give a result per value of."),
        period: z.enum(PERIODS).optional().describe("How a date column in groupBy groups rows; month when omitted."),
        bins: z.number().int().min(2).max(50).optional().describe("Cut a numeric measure column in groupBy into this many equal ranges."),
        weighted: z.boolean().optional(),
        base: z
          .enum(["answered", "asked", "all"])
          .optional()
          .describe("Leave out: the tool takes those who answered, or for a ticked option those asked its question. all also counts rows never asked as not ticking it - only when the question asks for a share of everyone."),
        documentIds: z.array(z.string().min(1)).optional(),
      }),
      execute: async ({ documentIds, ...query }) => {
        session.onProgress?.({ phase: "searching_evidence", message: "Computing from a data table", detail: query.table });
        if (!data) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { tool: "queryDataTable", reason: "This graph holds no data tables." });
        }
        const scoped = dataScope(documentIds);
        if (scoped.mismatch) {
          return structuredObservation("GRAPH_DOCUMENT_SCOPE_MISMATCH", scoped.mismatch);
        }
        try {
          const result = await queryDataTable(data, query, scoped.documentIds);
          const text = renderDataResult(result);
          return {
            text,
            documentIds: [result.table.documentId],
            citations: [named({ quote: citedDataResult(text), documentId: result.table.documentId, entityId: null, entityName: null })],
          };
        } catch (error) {
          if (error instanceof DataQueryError) {
            return structuredObservation("INVALID_DATA_QUERY", { tool: "queryDataTable", reason: error.message });
          }
          if (error instanceof DataValuesMissingError) {
            return structuredObservation("DATA_VALUES_UNAVAILABLE", { tool: "queryDataTable", reason: error.message });
          }
          throw error;
        }
      },
    }),
    sqlDataTables: tool({
      description: `Run one read-only SQL SELECT (DuckDB dialect) over the graph's data tables, for what queryDataTable cannot express: a ratio or difference of columns, a cross-tabulation of three or more columns, a derived variable, a join of two tables, a top ten.

Name each table by the SQL name findDataColumns gives it, and its columns exactly as findDataColumns lists them, in double quotes when they hold spaces or symbols ("S08_oral_JAK"). A coded column's labels are the column "<name> (label)". Blanks are NULL; a number column is DOUBLE, a date column TIMESTAMP, any other VARCHAR. Weigh rows yourself when the table has a weight column: SUM(x * w) / SUM(w). Prefer queryDataTable for a count, share, mean or distribution: it states bases and weights for you. The result shows your SQL; say in the answer what it computed.`,
      inputSchema: z.object({
        sql: z.string().min(1).max(8_000).describe("One SELECT over the data tables' SQL names."),
        documentIds: z.array(z.string().min(1)).optional(),
      }),
      execute: async ({ sql, documentIds }, options) => {
        session.onProgress?.({ phase: "searching_evidence", message: "Computing from data tables with SQL" });
        if (!data) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { tool: "sqlDataTables", reason: "This graph holds no data tables." });
        }
        const scoped = dataScope(documentIds);
        if (scoped.mismatch) {
          return structuredObservation("GRAPH_DOCUMENT_SCOPE_MISMATCH", scoped.mismatch);
        }
        const allowed = new Set(
          data.tables
            .filter((table) => scoped.documentIds === undefined || scoped.documentIds.includes(table.documentId))
            .map((table) => table.id),
        );
        try {
          const result = await runDataSql(data, sql, allowed, options?.abortSignal);
          const documents = [...new Set(result.tables.map((table) => table.documentId))];
          return {
            text: result.text,
            documentIds: documents,
            citations: documents.map((documentId) =>
              named({ quote: citedDataResult(result.text), documentId, entityId: null, entityName: null }),
            ),
          };
        } catch (error) {
          if (error instanceof DataQueryError) {
            return structuredObservation("INVALID_DATA_QUERY", { tool: "sqlDataTables", reason: error.message });
          }
          if (error instanceof DataValuesMissingError) {
            return structuredObservation("DATA_VALUES_UNAVAILABLE", { tool: "sqlDataTables", reason: error.message });
          }
          throw error;
        }
      },
    }),
    readDocumentEvidence: tool({
      description: `Read an ordered window of source quotes from one document id returned by listDocuments.

Use this for summaries or walkthroughs of a single document when searchGraph is not enough. Prefer searchGraph with documentIds for questions about entities in that document.`,
      inputSchema: z.object({
        documentId: z.string().min(1),
        startIndex: z.number().int().min(0).optional().default(0),
        count: z.number().int().min(1).max(TOOL_DOCUMENT_QUOTE_MAX).optional().default(TOOL_DOCUMENT_QUOTE_DEFAULT),
      }),
      execute: async ({ documentId, startIndex, count }) => {
        const documents = listGraphDocuments(session.dataset);
        if (!documents.some((document) => document.id === documentId)) {
          return structuredObservation("UNKNOWN_DOCUMENT", {
            documentId,
            availableDocuments: documents,
          });
        }
        const hits = evidenceForDocument(session.dataset, documentId, startIndex ?? 0, count ?? TOOL_DOCUMENT_QUOTE_DEFAULT);
        if (hits.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { documentId, tool: "readDocumentEvidence" });
        }
        return {
          documentId,
          citations: hits.map((hit) =>
            named({
              quote: hit.quote,
              documentId: hit.documentId,
              entityId: hit.entityId,
              entityName: hit.entityName,
            }),
          ),
        };
      },
    }),
    getEntityEvidence: tool({
      description: "Fetch source quotes that mention a known entity id. Use after searchEntities or searchGraph when you need verbatim grounding for that entity.",
      inputSchema: z.object({
        entityId: z.string().min(1),
      }),
      execute: async ({ entityId }) => {
        const exists = session.dataset.nodes.some((node) => String(node.id ?? "") === entityId);
        if (!exists) {
          return structuredObservation("UNKNOWN_ENTITY", { entityId });
        }
        const hits = evidenceForEntity(session.dataset, entityId, ENTITY_SOURCE_CHUNK_MAX);
        if (hits.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { entityId, tool: "getEntityEvidence" });
        }
        return {
          entityId,
          citations: hits.map((hit) =>
            named({
              quote: hit.quote,
              documentId: hit.documentId,
              entityId: hit.entityId,
              entityName: hit.entityName,
            }),
          ),
        };
      },
    }),
    getRelationEvidence: tool({
      description: "Fetch source quotes that support a known relation id. Use after searchRelations when you need the passages behind an edge.",
      inputSchema: z.object({
        relationId: z.string().min(1),
      }),
      execute: async ({ relationId }) => {
        const exists = session.dataset.edges.some((edge) => String(edge.id ?? "") === relationId);
        if (!exists) {
          return structuredObservation("UNKNOWN_RELATION", { relationId });
        }
        const hits = evidenceForRelation(session.dataset, relationId, EDGE_EVIDENCE_CHUNK_MAX);
        if (hits.length === 0) {
          return structuredObservation("GRAPH_EMPTY_RESULT", { relationId, tool: "getRelationEvidence" });
        }
        return {
          relationId,
          citations: hits.map((hit) =>
            named({
              quote: hit.quote,
              documentId: hit.documentId,
              entityId: hit.entityId,
              entityName: hit.entityName,
            }),
          ),
        };
      },
    }),
  };
}

export type AskTools = ReturnType<typeof createAskTools>;

/**
 * The question each document is read for: as the user asked it, with the
 * model's wording when that differs, marked as the agent's focus. A rewording
 * can drop what the asker said - which studies, groups or sources they mean -
 * and documents are then screened and read for less than was asked; it can
 * also restate a rule - "an explicit date" as "dated that year", "findings for
 * a market" as "reports on that market alone" - so that readers count what the
 * asker left out or leave out what they meant to count. So the asker's words
 * come first and set the rules, and the model's say only where to look; a
 * follow-up, in turn, needs the conversation the model's wording resolves.
 */
export function readingQuestion(asked: string | undefined, worded: string): string {
  const own = asked?.trim();
  return !own || own === worded.trim()
    ? worded
    : `${own}\n\nThe agent's focus for each document: ${worded.trim()}\n` +
        "The question as asked above sets what counts, what is included and what is left out, in its own words; where the agent's wording states one of those rules otherwise, follow the question as asked.";
}

/** The words a document's passages are searched with when the model gives none: the asked question's and the model's, without the note that tells them apart. */
export function readingWords(asked: string | undefined, worded: string): string {
  const own = asked?.trim();
  return !own || own === worded.trim() ? worded : `${own}\n${worded.trim()}`;
}

/** Passages packed into sections of one reading's size, at most the sections a document may add. */
export function packSections(
  passages: DocumentPassage[],
  most = PER_DOCUMENT_MAX_SECTIONS,
  limit = PER_DOCUMENT_CONTEXT_CHAR_LIMIT - SECTION_HEADER_ROOM,
): DocumentPassage[][] {
  const sections: DocumentPassage[][] = [];
  let current: DocumentPassage[] = [];
  let used = 0;
  for (const passage of passages) {
    const size = passage.text.length + passage.sectionPath.join(" > ").length + 16;
    if (current.length && used + size > limit) {
      sections.push(current);
      if (sections.length >= most - 1) {
        return sections;
      }
      current = [];
      used = 0;
    }
    current.push(passage);
    used += size;
  }
  if (current.length) sections.push(current);
  return sections.slice(0, most - 1);
}

// Room in a section for the document's name, folder and the note on which reading it is.
const SECTION_HEADER_ROOM = 600;
/** So few documents named for a reading are the question's own, each worth reading whole. */
const NAMED_FEW = 3;

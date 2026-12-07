import { nHopNodeIds } from "@/lib/graph-geometry";
import { documentDisplayName, evidenceDocumentId, evidenceEntityId, evidenceRelationId, isClaimed } from "@/lib/evidence";
import { communityMemberIds } from "../graph-filter";
import type { GraphDataset } from "../protocol/schema";
import {
  ACCESSIBLE_RELATIONS_LIMIT,
  COMMUNITY_BLEND_DISTANCE_WEIGHT,
  COMMUNITY_BLEND_RATING_WEIGHT,
  COMMUNITY_RATING_MAX,
  EDGE_EVIDENCE_CHAR_LIMIT,
  EDGE_EVIDENCE_CHUNK_MAX,
  ENTITY_SOURCE_CHUNK_CHAR_LIMIT,
  ENTITY_SOURCE_CHUNK_MAX,
  GLOBAL_CONTRIBUTING_ENTITY_OVERSAMPLE_FACTOR,
  GLOBAL_ENTITY_BLEND_COMMUNITY_WEIGHT,
  GLOBAL_ENTITY_BLEND_ENTITY_WEIGHT,
  GRAPH_LOCAL_ENTITY_EVIDENCE_MULTIPLIER,
  GRAPH_LOCAL_ENTITY_TOP_K_MIN,
  GRAPH_LOCAL_ENTITY_TOP_K_RATIO,
  GRAPH_LOCAL_RELATION_TOP_K_FLOOR,
  LOCAL_BACKDROP_COMMUNITY_CAP,
  RELATION_BLEND_DISTANCE_WEIGHT,
  RELATION_BLEND_TOPOLOGY_WEIGHT,
  RRF_K,
} from "./constants";
import { asNumber, asString, asStringArray, distanceFromScore, scoreCounts, termCounts, TermIndex, tokenize } from "./score";
import { TopK } from "./ranking";
import type { CommunityHit, EntityHit, EvidenceHit, GraphDocument, RelationHit } from "./types";
import { Bm25Index } from "./bm25";
import { chunkText, passageIndex } from "./passages";

export function fuseRrf<T extends { id: string }>(left: T[], right: T[], topK: number): T[] {
  const scores = new Map<string, number>();
  const items = new Map<string, T>();
  const add = (list: T[]) => {
    list.forEach((item, rank) => {
      scores.set(item.id, (scores.get(item.id) ?? 0) + 1 / (RRF_K + rank + 1));
      if (!items.has(item.id)) {
        items.set(item.id, item);
      }
    });
  };
  add(left);
  add(right);
  return [...items.values()]
    .sort((a, b) => (scores.get(b.id) ?? 0) - (scores.get(a.id) ?? 0))
    .slice(0, topK);
}

export function nodeName(node: Record<string, unknown>): string {
  return asString(node.name ?? node.title ?? node.id);
}

export function nodeType(node: Record<string, unknown>): string {
  return asString(node.primary_type ?? node.type ?? "Unknown");
}

export function edgeEnds(edge: Record<string, unknown>): { source: string; target: string } {
  return {
    source: asString(edge.source_node_id ?? edge.source),
    target: asString(edge.target_node_id ?? edge.target),
  };
}

export function searchEntities(
  dataset: GraphDataset,
  query: string,
  topK = 12,
): EntityHit[] {
  const terms = tokenize(query);
  if (terms.length === 0) {
    return [];
  }
  const index = graphIndexes(dataset);
  // A name or alias match counts three times a description's.
  index.entityNames ??= new TermIndex(dataset.nodes.map((node) => `${nodeName(node)} ${asStringArray(node.aliases).join(" ")}`));
  index.entityDescriptions ??= new TermIndex(dataset.nodes.map((node) => asString(node.description)));
  const names = index.entityNames.score(terms);
  const descriptions = index.entityDescriptions.score(terms);
  const top = new TopK(Math.floor(topK));
  for (const position of new Set([...names.keys(), ...descriptions.keys()])) {
    const score = (names.get(position) ?? 0) * 3 + (descriptions.get(position) ?? 0);
    if (score > 0 && asString(dataset.nodes[position]!.id)) top.offer(position, score);
  }
  return top.ranked().map(({ position, score }) => {
    const node = dataset.nodes[position]!;
    return {
      id: asString(node.id),
      name: nodeName(node),
      type: nodeType(node),
      description: asString(node.description),
      score,
      distance: distanceFromScore(score),
    };
  });
}

/**
 * What the graph tools search, tokenised once per loaded graph rather than on
 * every call, built as each is first needed and dropped with the graph.
 */
interface GraphIndexes {
  names?: Map<string, string>;
  entityNames?: TermIndex;
  entityDescriptions?: TermIndex;
  relations?: TermIndex;
  communities?: CommunityTerms[];
  evidence?: EvidenceIndex;
}

interface CommunityTerms {
  title: Map<string, number>;
  summary: Map<string, number>;
  members: Map<string, number>;
  findings: Map<string, number>[];
}

interface EvidenceIndex {
  quotes: string[];
  lowered: string[];
  terms: TermIndex;
  /** The quotes about each entity, by position. */
  byEntity: Map<string, number[]>;
  /** The quotes each entity name occurs in, by position, as names are asked for. */
  mentions: Map<string, number[]>;
  /** Every lowered quote in one text, and where each starts in it, built when a name is first looked for. */
  joined?: string;
  starts?: Int32Array;
}

/** Names whose quotes are kept per graph; past it the list starts again. */
const MENTIONS_KEPT = 20_000;
const QUOTE_SEPARATOR = "\u0000";

const indexes = new WeakMap<GraphDataset, GraphIndexes>();

function graphIndexes(dataset: GraphDataset): GraphIndexes {
  let index = indexes.get(dataset);
  if (!index) {
    index = {};
    indexes.set(dataset, index);
  }
  return index;
}

export function searchCommunities(
  dataset: GraphDataset,
  query: string,
  topK = 8,
  options?: { level?: number; scanAll?: boolean },
): CommunityHit[] {
  const terms = tokenize(query);
  const scanAll = options?.scanAll ?? false;
  const level = options?.level ?? 0;
  if (!scanAll && terms.length === 0) {
    return [];
  }
  const nameById = entityNameIndex(dataset);
  const index = graphIndexes(dataset);
  const counted = terms.length === 0 ? undefined : (index.communities ??= dataset.communities.map((community) => communityTerms(community, nameById)));
  const hits = dataset.communities
    .map((community, position) => toCommunityHit(community, nameById, terms, counted?.[position]))
    .filter((hit) => hit.id && hit.level === level)
    .filter((hit) => scanAll || hit.score > 0)
    .sort((left, right) => {
      const blend = blendedCommunityScore(left) - blendedCommunityScore(right);
      return blend !== 0 ? blend : right.score - left.score;
    });
  return scanAll ? hits : hits.slice(0, topK);
}

export function blendedCommunityScore(hit: { distance: number; rating: number | null }): number {
  const ratingPenalty =
    typeof hit.rating === "number"
      ? 1 - Math.max(0, Math.min(COMMUNITY_RATING_MAX, hit.rating)) / COMMUNITY_RATING_MAX
      : 0.5;
  return COMMUNITY_BLEND_DISTANCE_WEIGHT * hit.distance + COMMUNITY_BLEND_RATING_WEIGHT * ratingPenalty;
}

/** Marks a hit whose edge every source only claims, leaving a reported one as it was. */
function claimedMark(edge: Record<string, unknown>): Pick<RelationHit, "claimed"> {
  return isClaimed(edge) ? { claimed: true } : {};
}

export function searchRelations(
  dataset: GraphDataset,
  query: string,
  topK = 20,
): RelationHit[] {
  const terms = tokenize(query);
  if (terms.length === 0) {
    return [];
  }
  const nameById = entityNameIndex(dataset);
  const relationText = (edge: Record<string, unknown>) => {
    const ends = edgeEnds(edge);
    return {
      ends,
      sourceName: nameById.get(ends.source) ?? ends.source,
      targetName: nameById.get(ends.target) ?? ends.target,
      relationType: asString(edge.relation_type ?? "RELATED"),
      description: asString(edge.description),
    };
  };
  const index = graphIndexes(dataset);
  index.relations ??= new TermIndex(
    dataset.edges.map((edge) => {
      const { sourceName, targetName, relationType, description } = relationText(edge);
      return `${sourceName} ${targetName} ${relationType} ${description}`;
    }),
  );
  const top = new TopK(Math.floor(topK));
  for (const [position, score] of index.relations.score(terms)) {
    if (score > 0 && asString(dataset.edges[position]!.id)) top.offer(position, score);
  }
  return top.ranked().map(({ position, score }) => {
    const edge = dataset.edges[position]!;
    const { ends, sourceName, targetName, relationType, description } = relationText(edge);
    return {
      id: asString(edge.id),
      sourceId: ends.source,
      targetId: ends.target,
      sourceName,
      targetName,
      relationType,
      description,
      weight: asNumber(edge.weight ?? edge.confidence, 1),
      score,
      distance: distanceFromScore(score),
      ...claimedMark(edge),
    };
  });
}

/**
 * Quotes and chunks ranked by BM25 against a query.
 *
 * The rows are those it always searched - every evidence quote and every
 * chunk - indexed once per loaded graph rather than rescanned per question.
 * BM25 weighs a rare term above a common one and does not let a long chunk
 * win by length alone, which a raw match count did. Quotes and chunks are
 * ranked in indexes of their own and fused by reciprocal rank: in one index a
 * sentence-long quote sets the average length every chunk is measured
 * against, and chunks would rank by brevity. The chunks' index is the one
 * passage search uses.
 */
export function searchEvidence(
  dataset: GraphDataset,
  query: string,
  topK = 12,
): EvidenceHit[] {
  if (tokenize(query).length === 0) {
    return [];
  }
  const quotes = quoteIndex(dataset);
  const fromQuotes = quotes.bm25
    .search(query, topK, (position) => Boolean(quotes.rows[position]!.quote))
    .map(({ position, score }) => ({ ...quotes.rows[position]!, score, distance: distanceFromScore(score) }));
  const nameById = entityNameIndex(dataset);
  const fromChunks = passageIndex(dataset)
    .bm25.search(query, topK, (position) => Boolean(chunkText(dataset.chunks[position]!)))
    .map(({ position, score }) => {
      const row = dataset.chunks[position]!;
      return {
        ...evidenceRow(row, asString(row.id) || `chunk_${position}`, chunkText(row), nameById),
        score,
        distance: distanceFromScore(score),
      };
    });
  return fuseRrf(fromQuotes, fromChunks, topK);
}

const quoteIndexes = new WeakMap<GraphDataset, { rows: EvidenceHit[]; bm25: Bm25Index }>();

function quoteIndex(dataset: GraphDataset): { rows: EvidenceHit[]; bm25: Bm25Index } {
  const known = quoteIndexes.get(dataset);
  if (known) {
    return known;
  }
  const nameById = entityNameIndex(dataset);
  const rows = dataset.evidence.map((source, index) =>
    evidenceRow(source, asString(source.id) || `evidence_${index}`, asString(source.quote ?? source.sentence ?? source.content), nameById),
  );
  const index = { rows, bm25: new Bm25Index(rows.map((hit) => hit.quote)) };
  quoteIndexes.set(dataset, index);
  return index;
}

function evidenceRow(source: Record<string, unknown>, id: string, quote: string, nameById: Map<string, string>): EvidenceHit {
  const entityId = evidenceEntityId(source);
  return {
    id,
    quote,
    documentId: evidenceDocumentId(source),
    entityId,
    entityName: entityId ? nameById.get(entityId) ?? null : null,
    relationId: evidenceRelationId(source),
    score: 0,
    distance: 1,
  };
}

export function incidentRelations(dataset: GraphDataset, entityIds: string[]): RelationHit[] {
  const allowed = new Set(entityIds);
  const nameById = entityNameIndex(dataset);
  return dataset.edges
    .map((edge) => {
      const ends = edgeEnds(edge);
      if (!allowed.has(ends.source) && !allowed.has(ends.target)) {
        return null;
      }
      const weight = asNumber(edge.weight ?? edge.confidence, 1);
      return {
        id: asString(edge.id),
        sourceId: ends.source,
        targetId: ends.target,
        sourceName: nameById.get(ends.source) ?? ends.source,
        targetName: nameById.get(ends.target) ?? ends.target,
        relationType: asString(edge.relation_type ?? "RELATED"),
        description: asString(edge.description),
        weight,
        score: weight,
        distance: distanceFromScore(weight),
        ...claimedMark(edge),
      } satisfies RelationHit;
    })
    .filter((hit): hit is RelationHit => Boolean(hit?.id))
    .sort((left, right) => right.weight - left.weight)
    .slice(0, ACCESSIBLE_RELATIONS_LIMIT);
}

export function blendRelations(semantic: RelationHit[], topology: RelationHit[]): RelationHit[] {
  const semanticDistance = new Map(semantic.map((hit) => [hit.id, hit.distance]));
  const byId = new Map<string, RelationHit>();
  for (const hit of topology) {
    byId.set(hit.id, hit);
  }
  for (const hit of semantic) {
    if (!byId.has(hit.id)) {
      byId.set(hit.id, hit);
    }
  }
  return [...byId.values()]
    .map((hit) => {
      const distance = semanticDistance.get(hit.id) ?? 1;
      const blended =
        RELATION_BLEND_DISTANCE_WEIGHT * (1 - Math.min(1, distance)) +
        RELATION_BLEND_TOPOLOGY_WEIGHT * Math.min(1, hit.weight);
      return { ...hit, score: blended, distance: 1 - blended };
    })
    .sort((left, right) => right.score - left.score);
}

export function communitiesForEntities(
  dataset: GraphDataset,
  entityIds: string[],
  maxCommunities = LOCAL_BACKDROP_COMMUNITY_CAP,
  level = 0,
): CommunityHit[] {
  const wanted = new Set(entityIds);
  const nameById = entityNameIndex(dataset);
  const hits: CommunityHit[] = [];
  for (const community of dataset.communities) {
    const hit = toCommunityHit(community, nameById, []);
    if (!hit.id || hit.level !== level) {
      continue;
    }
    const overlap = hit.memberIds.filter((id) => wanted.has(id)).length;
    if (overlap === 0) {
      continue;
    }
    hits.push({ ...hit, score: overlap, distance: 0 });
  }
  return hits.sort((left, right) => right.score - left.score).slice(0, maxCommunities);
}

export function evidenceForEntities(
  dataset: GraphDataset,
  entityIds: string[],
  query: string,
  topK: number,
): EvidenceHit[] {
  const allowed = new Set(entityIds);
  const nameById = entityNameIndex(dataset);
  const terms = tokenize(query);
  const names = [...allowed].map((id) => (nameById.get(id) ?? "").toLowerCase()).filter(Boolean);
  const index = evidenceIndex(dataset);
  // A quote counts when it is about one of the entities, names one, or holds a query term.
  const matched = index.terms.score(terms);
  const mentioning = new Set(names.flatMap((name) => mentionsOf(index, name)));
  const related = new Set([...allowed].flatMap((id) => index.byEntity.get(id) ?? []));
  const top = new TopK(Math.floor(topK * GRAPH_LOCAL_ENTITY_EVIDENCE_MULTIPLIER));
  for (const position of new Set([...matched.keys(), ...mentioning, ...related])) {
    if (!index.quotes[position]) continue;
    top.offer(position, (related.has(position) ? 2 : 0) + (mentioning.has(position) ? 2 : 0) + (matched.get(position) ?? 0));
  }
  return top.ranked().map(({ position, score }) => {
    const row = dataset.evidence[position]!;
    const entityId = evidenceEntityId(row);
    return {
      id: asString(row.id) || `evidence_${position}`,
      quote: index.quotes[position]!,
      documentId: asString(row.document_id ?? row.file_id),
      entityId,
      entityName: entityId ? nameById.get(entityId) ?? null : null,
      relationId: evidenceRelationId(row),
      score,
      distance: distanceFromScore(score),
    } satisfies EvidenceHit;
  });
}

function evidenceIndex(dataset: GraphDataset): EvidenceIndex {
  const index = graphIndexes(dataset);
  if (!index.evidence) {
    const quotes = dataset.evidence.map((row) => asString(row.quote ?? row.sentence ?? row.content));
    const byEntity = new Map<string, number[]>();
    dataset.evidence.forEach((row, position) => {
      const entityId = evidenceEntityId(row);
      if (!entityId) return;
      const positions = byEntity.get(entityId);
      if (positions) positions.push(position);
      else byEntity.set(entityId, [position]);
    });
    index.evidence = { quotes, lowered: quotes.map((quote) => quote.toLowerCase()), terms: new TermIndex(quotes), byEntity, mentions: new Map() };
  }
  return index.evidence;
}

/** The quotes an entity's lower-cased name occurs in, anywhere in their text, as a substring. */
function mentionsOf(index: EvidenceIndex, name: string): number[] {
  let found = index.mentions.get(name);
  if (!found) {
    found = name.includes(QUOTE_SEPARATOR)
      ? index.lowered.flatMap((quote, position) => (quote.includes(name) ? [position] : []))
      : occurrences(index, name);
    if (index.mentions.size >= MENTIONS_KEPT) index.mentions.clear();
    index.mentions.set(name, found);
  }
  return found;
}

/**
 * The quotes a name occurs in, found by searching every quote at once: one
 * native search over their joined text, rather than one call per quote. A
 * name without the separator cannot match across two quotes.
 */
function occurrences(index: EvidenceIndex, name: string): number[] {
  if (index.joined === undefined) {
    index.joined = index.lowered.join(QUOTE_SEPARATOR);
    index.starts = new Int32Array(index.lowered.length);
    let offset = 0;
    index.lowered.forEach((quote, position) => {
      index.starts![position] = offset;
      offset += quote.length + QUOTE_SEPARATOR.length;
    });
  }
  const { joined, starts } = index as Required<EvidenceIndex>;
  const found: number[] = [];
  for (let at = joined.indexOf(name); at !== -1; ) {
    // The quote the match starts in: the last whose start is at or before it.
    let low = 0;
    let high = starts.length - 1;
    while (low < high) {
      const middle = (low + high + 1) >> 1;
      if (starts[middle]! <= at) low = middle;
      else high = middle - 1;
    }
    found.push(low);
    at = low + 1 < starts.length ? joined.indexOf(name, starts[low + 1]) : -1;
  }
  return found;
}

export function contributingEntities(
  dataset: GraphDataset,
  communities: CommunityHit[],
  query: string,
  topK: number,
): EntityHit[] {
  const memberIds = new Set(communities.flatMap((community) => community.memberIds));
  const communityDistance = new Map<string, number>();
  for (const community of communities) {
    for (const memberId of community.memberIds) {
      const prior = communityDistance.get(memberId);
      if (prior === undefined || community.distance < prior) {
        communityDistance.set(memberId, community.distance);
      }
    }
  }
  const lexical = new Map(
    searchEntities(dataset, query, topK * GLOBAL_CONTRIBUTING_ENTITY_OVERSAMPLE_FACTOR).map((hit) => [hit.id, hit]),
  );
  return dataset.nodes
    .filter((node) => memberIds.has(asString(node.id)))
    .map((node) => {
      const id = asString(node.id);
      const lexicalHit = lexical.get(id);
      const entityDistance = lexicalHit?.distance ?? 1;
      const inherited = communityDistance.get(id) ?? 1;
      const distance =
        GLOBAL_ENTITY_BLEND_ENTITY_WEIGHT * entityDistance + GLOBAL_ENTITY_BLEND_COMMUNITY_WEIGHT * inherited;
      return {
        id,
        name: nodeName(node),
        type: nodeType(node),
        description: asString(node.description),
        score: lexicalHit?.score ?? 1 / Math.max(0.05, distance),
        distance,
      } satisfies EntityHit;
    })
    .sort((left, right) => left.distance - right.distance)
    .slice(0, topK);
}

export function maybePromoteToSuperCommunity(dataset: GraphDataset, hits: CommunityHit[]): CommunityHit[] {
  if (hits.length < 2) {
    return hits;
  }
  if (hits.some((hit) => hit.level !== 0)) {
    return hits;
  }
  const parentIds = new Set(hits.map((hit) => hit.parentCommunityId));
  if (parentIds.size !== 1) {
    return hits;
  }
  const [parentId] = [...parentIds];
  if (!parentId) {
    return hits;
  }
  const parent = dataset.communities.find((community) => asString(community.id) === parentId);
  if (!parent) {
    return hits;
  }
  const bestDistance = hits.reduce((min, hit) => Math.min(min, hit.distance), Number.POSITIVE_INFINITY);
  return [
    {
      ...toCommunityHit(parent, entityNameIndex(dataset), []),
      score: hits.reduce((sum, hit) => sum + hit.score, 0),
      distance: bestDistance,
    },
  ];
}

export function neighborhood(
  dataset: GraphDataset,
  seedId: string,
  hops = 1,
): { entities: EntityHit[]; relations: RelationHit[] } {
  const layoutEdges = dataset.edges.map((edge) => {
    const ends = edgeEnds(edge);
    return { source: ends.source, target: ends.target };
  });
  const ids = nHopNodeIds(layoutEdges, [seedId], Math.max(1, Math.min(3, hops)));
  const nameById = entityNameIndex(dataset);
  const entities = dataset.nodes
    .filter((node) => ids.has(asString(node.id)))
    .map((node) => ({
      id: asString(node.id),
      name: nodeName(node),
      type: nodeType(node),
      description: asString(node.description),
      score: asString(node.id) === seedId ? 10 : 1,
      distance: asString(node.id) === seedId ? 0 : 0.5,
    }));
  const relations = dataset.edges
    .map((edge) => {
      const ends = edgeEnds(edge);
      if (!ids.has(ends.source) || !ids.has(ends.target)) {
        return null;
      }
      return {
        id: asString(edge.id),
        sourceId: ends.source,
        targetId: ends.target,
        sourceName: nameById.get(ends.source) ?? ends.source,
        targetName: nameById.get(ends.target) ?? ends.target,
        relationType: asString(edge.relation_type ?? "RELATED"),
        description: asString(edge.description),
        weight: asNumber(edge.weight ?? edge.confidence, 1),
        score: 1,
        distance: 0.5,
        ...claimedMark(edge),
      } satisfies RelationHit;
    })
    .filter((hit): hit is RelationHit => Boolean(hit?.id));
  return { entities, relations };
}

export function localTopK(topK: number): { entityTopK: number; relationTopK: number } {
  return {
    entityTopK: Math.max(GRAPH_LOCAL_ENTITY_TOP_K_MIN, Math.ceil(topK * GRAPH_LOCAL_ENTITY_TOP_K_RATIO)),
    relationTopK: Math.max(GRAPH_LOCAL_RELATION_TOP_K_FLOOR, topK),
  };
}

/** Each entity's name by id, built once per loaded graph; read it, never change it. */
export function entityNameIndex(dataset: GraphDataset): Map<string, string> {
  const index = graphIndexes(dataset);
  index.names ??= new Map(dataset.nodes.map((node) => [asString(node.id), nodeName(node)]));
  return index.names;
}

export function listGraphDocuments(dataset: GraphDataset): GraphDocument[] {
  const quoteCount = new Map<string, number>();
  const bump = (id: string) => {
    if (!id) {
      return;
    }
    quoteCount.set(id, (quoteCount.get(id) ?? 0) + 1);
  };
  for (const row of dataset.evidence) {
    bump(documentIdOf(row));
  }
  for (const row of dataset.chunks) {
    bump(documentIdOf(row));
  }
  const byId = new Map<string, GraphDocument>();
  for (const document of dataset.documents) {
    const id = asString(document.id);
    if (!id) {
      continue;
    }
    byId.set(id, {
      id,
      title: documentDisplayName(document),
      path: asString(document.path ?? document.source_uri),
      quoteCount: quoteCount.get(id) ?? 0,
    });
  }
  for (const [id, count] of quoteCount) {
    if (!byId.has(id)) {
      byId.set(id, { id, title: id, path: "", quoteCount: count });
    }
  }
  return [...byId.values()].sort((left, right) => left.title.localeCompare(right.title));
}

export function evidenceForDocument(
  dataset: GraphDataset,
  documentId: string,
  startIndex = 0,
  count = 8,
): EvidenceHit[] {
  return allQuotes(dataset)
    .filter((hit) => hit.documentId === documentId && hit.quote)
    .slice(Math.max(0, startIndex), Math.max(0, startIndex) + Math.max(1, count));
}

export function evidenceForEntity(dataset: GraphDataset, entityId: string, limit = ENTITY_SOURCE_CHUNK_MAX): EvidenceHit[] {
  const node = dataset.nodes.find((item) => asString(item.id) === entityId);
  if (!node) {
    return [];
  }
  const name = nodeName(node).toLowerCase();
  const relatedRelations = new Set(
    dataset.edges
      .filter((edge) => {
        const ends = edgeEnds(edge);
        return ends.source === entityId || ends.target === entityId;
      })
      .map((edge) => asString(edge.id)),
  );
  return allQuotes(dataset)
    .filter((hit) => {
      if (hit.entityId === entityId) {
        return true;
      }
      if (hit.relationId && relatedRelations.has(hit.relationId)) {
        return true;
      }
      return Boolean(name) && hit.quote.toLowerCase().includes(name);
    })
    .map((hit) => ({ ...hit, quote: hit.quote.slice(0, ENTITY_SOURCE_CHUNK_CHAR_LIMIT) }))
    .slice(0, limit);
}

export function evidenceForRelation(
  dataset: GraphDataset,
  relationId: string,
  limit = EDGE_EVIDENCE_CHUNK_MAX,
): EvidenceHit[] {
  const edge = dataset.edges.find((item) => asString(item.id) === relationId);
  if (!edge) {
    return [];
  }
  const ends = edgeEnds(edge);
  return allQuotes(dataset)
    .filter((hit) => hit.relationId === relationId || hit.entityId === ends.source || hit.entityId === ends.target)
    .map((hit) => ({ ...hit, quote: hit.quote.slice(0, EDGE_EVIDENCE_CHAR_LIMIT) }))
    .slice(0, limit);
}

export function documentIdOf(row: Record<string, unknown>): string {
  return evidenceDocumentId(row);
}

/** A community's searchable texts, tokenised: its title, summary, members' names and findings. */
function communityTerms(community: Record<string, unknown>, nameById: Map<string, string>): CommunityTerms {
  return {
    title: termCounts(asString(community.title ?? community.name ?? community.id)),
    summary: termCounts(asString(community.summary ?? community.report)),
    members: termCounts(communityMemberIds(community).map((id) => nameById.get(id) ?? "").join(" ")),
    findings: asFindings(community).map((finding) => termCounts(`${finding.summary} ${finding.explanation}`)),
  };
}

function toCommunityHit(
  community: Record<string, unknown>,
  nameById: Map<string, string>,
  terms: string[],
  counted?: CommunityTerms,
): CommunityHit {
  const memberIds = communityMemberIds(community);
  const title = asString(community.title ?? community.name ?? community.id);
  const summary = asString(community.summary ?? community.report);
  const findings = asFindings(community);
  const ratingValue = asNumber(community.rating, Number.NaN);
  const parts = terms.length === 0 ? null : (counted ?? communityTerms(community, nameById));
  const score = !parts
    ? 0
    : scoreCounts(parts.title, terms) * 3 +
      scoreCounts(parts.summary, terms) * 2 +
      scoreCounts(parts.members, terms) +
      parts.findings.reduce((sum, finding) => sum + scoreCounts(finding, terms), 0);
  return {
    id: asString(community.id),
    title,
    summary,
    memberIds,
    rating: Number.isFinite(ratingValue) ? ratingValue : null,
    score,
    distance: distanceFromScore(score),
    findings,
    level: Math.max(0, Math.floor(asNumber(community.level, 0))),
    parentCommunityId: asString(community.parent_community_id) || null,
  };
}

function allQuotes(dataset: GraphDataset): EvidenceHit[] {
  const nameById = entityNameIndex(dataset);
  const fromEvidence = dataset.evidence.map((row, index) => quoteHit(row, index, "evidence", nameById));
  const fromChunks = dataset.chunks.map((row, index) => quoteHit(row, index, "chunk", nameById));
  return [...fromEvidence, ...fromChunks].filter((hit) => hit.quote);
}

function quoteHit(
  row: Record<string, unknown>,
  index: number,
  prefix: string,
  nameById: Map<string, string>,
): EvidenceHit {
  const quote = asString(row.quote ?? row.sentence ?? row.content ?? row.text);
  const entityId = evidenceEntityId(row);
  return {
    id: asString(row.id) || `${prefix}_${index}`,
    quote,
    documentId: documentIdOf(row),
    entityId,
    entityName: entityId ? nameById.get(entityId) ?? null : null,
    relationId: evidenceRelationId(row),
    score: 1,
    distance: 0.5,
  };
}

function asFindings(community: Record<string, unknown>): { summary: string; explanation: string }[] {
  const raw = community.findings;
  if (!Array.isArray(raw)) {
    return [];
  }
  return raw
    .map((item) => {
      if (!item || typeof item !== "object") {
        return null;
      }
      const row = item as Record<string, unknown>;
      const summary = asString(row.summary ?? row.title);
      if (!summary) {
        return null;
      }
      return { summary, explanation: asString(row.explanation ?? row.detail) };
    })
    .filter((item): item is { summary: string; explanation: string } => Boolean(item));
}

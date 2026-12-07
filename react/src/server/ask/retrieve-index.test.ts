import { evidenceEntityId, evidenceRelationId } from "@/lib/evidence";
import { describe, expect, it } from "vitest";
import { communityMemberIds } from "../graph-filter";
import type { GraphDataset } from "../protocol/schema";
import { GRAPH_LOCAL_ENTITY_EVIDENCE_MULTIPLIER } from "./constants";
import { edgeEnds, evidenceForEntities, nodeName, nodeType, searchCommunities, searchEntities, searchRelations } from "./retrieve";
import { asNumber, asString, asStringArray, distanceFromScore, scoreHaystack, tokenize } from "./score";

// The graph tools as they scored before their texts were indexed: every row
// tokenised on every call, sorted in full. The indexed tools must return
// exactly what these do.
const before = {
  searchEntities(dataset: GraphDataset, query: string, topK: number) {
    const terms = tokenize(query);
    if (terms.length === 0) return [];
    return dataset.nodes
      .map((node) => {
        const name = nodeName(node);
        const description = asString(node.description);
        const score = scoreHaystack(`${name} ${asStringArray(node.aliases).join(" ")}`, terms) * 3 + scoreHaystack(description, terms);
        return { id: asString(node.id), name, type: nodeType(node), description, score, distance: distanceFromScore(score) };
      })
      .filter((hit) => hit.id && hit.score > 0)
      .sort((left, right) => right.score - left.score)
      .slice(0, topK);
  },
  searchRelations(dataset: GraphDataset, query: string, topK: number) {
    const terms = tokenize(query);
    if (terms.length === 0) return [];
    const names = new Map(dataset.nodes.map((node) => [asString(node.id), nodeName(node)]));
    return dataset.edges
      .map((edge) => {
        const ends = edgeEnds(edge);
        const sourceName = names.get(ends.source) ?? ends.source;
        const targetName = names.get(ends.target) ?? ends.target;
        const relationType = asString(edge.relation_type ?? "RELATED");
        const description = asString(edge.description);
        const score = scoreHaystack(`${sourceName} ${targetName} ${relationType} ${description}`, terms);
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
        };
      })
      .filter((hit) => hit.id && hit.score > 0)
      .sort((left, right) => right.score - left.score)
      .slice(0, topK);
  },
  communityScores(dataset: GraphDataset, query: string) {
    const terms = tokenize(query);
    const names = new Map(dataset.nodes.map((node) => [asString(node.id), nodeName(node)]));
    return dataset.communities.map((community) => {
      const memberNames = communityMemberIds(community).map((id) => names.get(id) ?? "").join(" ");
      const findings = (community.findings as { summary: string; explanation: string }[]) ?? [];
      return (
        scoreHaystack(asString(community.title), terms) * 3 +
        scoreHaystack(asString(community.summary), terms) * 2 +
        scoreHaystack(memberNames, terms) +
        findings.reduce((sum, finding) => sum + scoreHaystack(`${finding.summary} ${finding.explanation}`, terms), 0)
      );
    });
  },
  evidenceForEntities(dataset: GraphDataset, entityIds: string[], query: string, topK: number) {
    const allowed = new Set(entityIds);
    const nameById = new Map(dataset.nodes.map((node) => [asString(node.id), nodeName(node)]));
    const terms = tokenize(query);
    const names = [...allowed].map((id) => (nameById.get(id) ?? "").toLowerCase()).filter(Boolean);
    return dataset.evidence
      .map((row, index) => {
        const quote = asString(row.quote ?? row.sentence ?? row.content);
        const entityId = evidenceEntityId(row);
        const haystack = quote.toLowerCase();
        const mentions = names.some((name) => name && haystack.includes(name));
        const relatedEntity = entityId ? allowed.has(entityId) : false;
        if (!quote || (!mentions && !relatedEntity && scoreHaystack(quote, terms) === 0)) return null;
        const score = (relatedEntity ? 2 : 0) + (mentions ? 2 : 0) + scoreHaystack(quote, terms);
        return {
          id: asString(row.id) || `evidence_${index}`,
          quote,
          documentId: asString(row.document_id ?? row.file_id),
          entityId,
          entityName: entityId ? (nameById.get(entityId) ?? null) : null,
          relationId: evidenceRelationId(row),
          score,
          distance: distanceFromScore(score),
        };
      })
      .filter((hit) => hit !== null)
      .sort((left, right) => right.score - left.score)
      .slice(0, topK * GRAPH_LOCAL_ENTITY_EVIDENCE_MULTIPLIER);
  },
};

/** A graph of invented words drawn unevenly, so scores tie often and terms repeat. */
function syntheticGraph(): GraphDataset {
  let seed = 11;
  const random = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32);
  const vocabulary = ["kelp", "otter", "otters", "harbour", "tide", "Tides", "quay", "studies", "study", "café", "cafe", "art", "start", "2024", "a", "of", "Ébène"];
  const words = (count: number) => Array.from({ length: count }, () => vocabulary[Math.floor(random() ** 2 * vocabulary.length)]).join(" ");
  const nodes = Array.from({ length: 300 }, (_, index) => ({
    id: index % 97 === 0 ? "" : `n${index}`,
    name: words(2),
    type: "Thing",
    description: index % 13 === 0 ? "" : words(12),
    aliases: index % 5 === 0 ? [words(1), words(1)] : [],
  }));
  const edges = Array.from({ length: 900 }, (_, index) => ({
    id: index % 101 === 0 ? "" : `e${index}`,
    source_node_id: `n${Math.floor(random() * 320)}`,
    target_node_id: `n${Math.floor(random() * 300)}`,
    relation_type: index % 3 ? "NEAR" : undefined,
    description: words(8),
    weight: index % 7 === 0 ? undefined : random(),
    assertion: index % 11 === 0 ? "claimed" : "reported",
  }));
  const evidence = Array.from({ length: 1200 }, (_, index) => ({
    id: index % 50 === 0 ? undefined : `v${index}`,
    entity_id: index % 3 === 0 ? `n${index % 300}` : null,
    relation_id: index % 3 === 1 ? `e${index % 900}` : null,
    document_id: `d${index % 7}`,
    quote: index % 41 === 0 ? "" : words(15),
  }));
  const communities = Array.from({ length: 40 }, (_, index) => ({
    id: `k${index}`,
    level: 0,
    title: words(3),
    summary: words(30),
    member_ids: Array.from({ length: 8 }, (_, member) => `n${(index * 8 + member) % 300}`),
    findings: index % 2 ? [{ summary: words(4), explanation: words(10) }, { summary: words(3), explanation: "" }] : [],
  }));
  return {
    graphId: "synthetic",
    nodes,
    edges,
    evidence,
    communities,
    documents: [],
    chunks: [],
    discardedWindows: [],
    rejectedRecords: [],
    failedDocuments: [],
    runReport: {},
    graphMetrics: {},
  } as GraphDataset;
}

const QUERIES = ["otter kelp", "kelp kelp tide", "Café studies of the harbour", "art", "2024 quay otters start", "Ébène", "of the", "nothing matches this"];

describe("indexed graph search", () => {
  const dataset = syntheticGraph();

  it("scores and orders entities, relations and communities exactly as scanning every row did", () => {
    for (const query of QUERIES) {
      for (const topK of [1, 7, 500]) {
        expect(searchEntities(dataset, query, topK), query).toEqual(before.searchEntities(dataset, query, topK));
        expect(
          searchRelations(dataset, query, topK).map(({ claimed: _claimed, ...hit }) => hit),
          query,
        ).toEqual(before.searchRelations(dataset, query, topK));
      }
      const scores = before.communityScores(dataset, query);
      const hits = searchCommunities(dataset, query, 100, { scanAll: true });
      expect(hits.map((hit) => hit.score), query).toEqual(hits.map((hit) => scores[Number(hit.id.slice(1))]));
    }
  });

  it("finds the same evidence for entities, mentioned by name anywhere in a quote or matching the query", { timeout: 30_000 }, () => {
    const groups = [["n3", "n6", "n9"], ["n1"], [], ["n12", "n24", "missing"], dataset.nodes.slice(0, 40).map((node) => asString(node.id))];
    for (const query of QUERIES) {
      for (const ids of groups) {
        for (const topK of [1, 40]) {
          expect(evidenceForEntities(dataset, ids, query, topK), `${query} ${ids.length}`).toEqual(
            before.evidenceForEntities(dataset, ids, query, topK),
          );
        }
      }
    }
  });
});

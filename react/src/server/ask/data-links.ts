/**
 * What a graph's data tables are linked to: the documents of the same study or
 * subject, and the graph entities their values name.
 *
 * A raw data file and the reports written from it are rarely in one folder -
 * an export lands beside other exports - but they share the distinctive words
 * of their names: a product, a study code, a client. A document is linked to a
 * data table when the words their file and folder names share are rare
 * enough, each weighted by how few documents have it (inverse document
 * frequency);
 * a table's own folder neighbours (`related_file_ids`) are linked too. A
 * graph entity is linked when its name, or one of its aliases, is a value
 * label, a text value or a column label of the table.
 */

import { documentDisplayName } from "@/lib/evidence";
import type { GraphDataset } from "../protocol/schema";
import { nodeName, nodeType } from "./retrieve";
import type { DataTable } from "./data-tables";

export interface DataTableLinks {
  /** Documents linked to each table, by table id, best first. */
  documents: Map<string, string[]>;
  /** Graph entities each table's values or columns name, by table id. */
  entities: Map<string, { id: string; name: string; type: string }[]>;
}

// Words of a file or folder name that say nothing about what it is about.
const GENERIC_WORDS = new Set([
  "data", "raw", "summarised", "summarized", "summary", "final", "draft", "report", "presentation",
  "global", "file", "files", "table", "sheet", "export", "copy", "version", "results", "result",
  "xlsx", "xls", "csv", "tsv", "pptx", "pdf", "docx", "json", "parquet", "sav", "the", "and", "for",
]);
// A document is linked when the rarity of the name words it shares - the log of
// how many documents there are over how many have each word - adds to this:
// one word a tenth of the documents have, or two that a quarter have.
const LINK_SCORE = 2;
const MAX_LINKED_DOCUMENTS = 25;
const MAX_LINKED_ENTITIES = 40;

/** Words of a file or folder name: letters and digits, at least three, not generic. */
export function nameWords(text: string): Set<string> {
  return new Set(
    text
      .toLowerCase()
      .split(/[^\p{L}\p{N}]+/u)
      .filter((word) => word.length >= 3 && !GENERIC_WORDS.has(word) && !/^\d+$/.test(word)),
  );
}

function documentWords(document: Record<string, unknown>): Set<string> {
  const source = String(document.source_uri ?? "");
  const path = decodeURIComponentSafe(source.replace(/^[a-z]+:\/\/[^/]*/i, ""));
  return nameWords([documentDisplayName(document) ?? "", String(document.folder ?? ""), path].join(" "));
}

export function dataTableLinks(dataset: GraphDataset, tables: readonly DataTable[]): DataTableLinks {
  const documents = dataset.documents.map((row) => ({
    id: String(row.file_id ?? row.document_id ?? row.id ?? ""),
    row,
    words: documentWords(row),
  }));
  const frequency = new Map<string, number>();
  for (const document of documents) for (const word of document.words) frequency.set(word, (frequency.get(word) ?? 0) + 1);
  const total = Math.max(documents.length, 1);
  const rarity = (word: string) => Math.log(total / (frequency.get(word) ?? 1));

  const linkedDocuments = new Map<string, string[]>();
  const nodesByName = entityNameIndex(dataset);
  const linkedEntities = new Map<string, { id: string; name: string; type: string }[]>();
  for (const table of tables) {
    const own = documents.find((document) => document.id === table.documentId);
    const words = new Set([...(own?.words ?? []), ...nameWords(table.name)]);
    const neighbours = new Set(
      Array.isArray(own?.row.related_file_ids) ? (own!.row.related_file_ids as unknown[]).map(String) : [],
    );
    const scored = documents
      .filter((document) => document.id !== table.documentId)
      .map((document) => {
        const shared = [...words].filter((word) => document.words.has(word));
        const score = shared.reduce((sum, word) => sum + rarity(word), 0);
        return { id: document.id, score, linked: neighbours.has(document.id) || score >= LINK_SCORE };
      })
      .filter((document) => document.linked)
      .sort((a, b) => b.score - a.score)
      .slice(0, MAX_LINKED_DOCUMENTS);
    linkedDocuments.set(table.id, scored.map((document) => document.id));

    const named = new Map<string, { id: string; name: string; type: string }>();
    const texts = table.columns.flatMap((column) => [
      ...Object.values(column.valueLabels),
      ...(column.type === "text" ? column.profile.top.map(([value]) => value) : []),
      ...(column.label ? [column.label] : []),
    ]);
    for (const text of texts) {
      for (const node of nodesByName.get(normalize(text)) ?? []) {
        if (named.size >= MAX_LINKED_ENTITIES) break;
        named.set(node.id, node);
      }
    }
    linkedEntities.set(table.id, [...named.values()]);
  }
  return { documents: linkedDocuments, entities: linkedEntities };
}

function entityNameIndex(dataset: GraphDataset): Map<string, { id: string; name: string; type: string }[]> {
  const index = new Map<string, { id: string; name: string; type: string }[]>();
  for (const node of dataset.nodes) {
    const entity = { id: String(node.id ?? ""), name: nodeName(node), type: nodeType(node) };
    const aliases = Array.isArray(node.aliases) ? node.aliases.map(String) : [];
    for (const name of [entity.name, ...aliases]) {
      const key = normalize(name);
      // A short name ("UK", "AD") matches too many words of a label to stand alone.
      if (key.length < 3) continue;
      const list = index.get(key) ?? [];
      if (!list.some((item) => item.id === entity.id)) list.push(entity);
      index.set(key, list);
    }
  }
  return index;
}

function normalize(text: string): string {
  return text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

function decodeURIComponentSafe(text: string): string {
  try {
    return decodeURIComponent(text);
  } catch {
    return text;
  }
}

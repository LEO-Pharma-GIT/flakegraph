/**
 * What a graph's data tables are linked to: the documents of the same study or
 * subject, and the graph entities their values name.
 *
 * A raw data file and the reports written from it are rarely in one folder -
 * an export lands beside other exports - but they share the distinctive words
 * of their names: a product, a study code, a client. A document is linked to a
 * data table when the words of their file names and own folders' names that
 * they share are rare enough, each weighted by how few folders have it
 * (inverse document frequency over folders, so a study of many files counts
 * once); the table's own folder neighbours (`related_file_ids`) are linked
 * too, and other data files are not. A graph entity is linked when its name,
 * or one of its aliases, is a value label, a text value or a column label of
 * the table - unless that is a word any survey uses ("Yes", "Other",
 * "Female") or labels several tables.
 *
 * Documents are named by the id the graph gives them (on Snowflake a hash of
 * the graph and file, elsewhere the file id), the id reading tools return.
 */

import { documentDisplayName } from "@/lib/evidence";
import type { GraphDataset } from "../protocol/schema";
import { nodeName, nodeType } from "./retrieve";
import type { DataTable } from "./data-tables";

export interface LinkedEntity {
  id: string;
  name: string;
  type: string;
}

export interface DataTableLinks {
  /** Documents linked to each table, by table id, best first. */
  documents: Map<string, string[]>;
  /** Graph entities each table's values or columns name, by table id. */
  entities: Map<string, LinkedEntity[]>;
}

// Words of a file or folder name that say nothing about what it is about, in
// the languages exports are named in.
const GENERIC_WORDS = new Set([
  // English
  "data", "raw", "summarised", "summarized", "summary", "final", "draft", "report", "reports",
  "presentation", "slides", "deck", "global", "file", "files", "table", "tables", "sheet", "export",
  "exports", "copy", "version", "results", "result", "the", "and", "for", "with", "from", "new", "old",
  "archive", "backup", "misc", "documents", "project", "study", "wave", "full", "update", "updated",
  // German, French, Spanish, Italian, Danish
  "rohdaten", "daten", "bericht", "präsentation", "praesentation", "ergebnisse", "auswertung",
  "données", "donnees", "brutes", "rapport", "résultats", "resultats", "datos", "informe",
  "presentación", "resultados", "dati", "grezzi", "risultati", "presentazione", "rapporto",
  "rådata", "rapporten", "resultater",
]);
// File extensions, whichever a source holds.
const EXTENSION = /\.[a-z0-9]{1,6}$/i;
// A word four or more digits long is a study or project code - unless it is a year.
const YEAR = /^(19|20)\d\d$/;
// A document is linked when the rarity of the name words it shares adds to
// this: one word at most a fifth of the folders have (a product, a client), or
// two more common ones together (a product and a study type).
const LINK_SCORE = Math.log(5);
const MAX_LINKED_DOCUMENTS = 25;
const MAX_LINKED_ENTITIES = 40;
// A value label that labels this many tables names no one thing.
const COMMON_LABEL_TABLES = 3;
// Answers any survey has: a name like these is no entity of the graph's subject.
const SURVEY_WORDS = new Set([
  "yes", "no", "other", "others", "none", "total", "all", "any", "both", "neither", "unknown",
  "missing", "refused", "don t know", "dont know", "do not know", "not applicable", "male", "female",
  "man", "woman", "men", "women", "never", "rarely", "sometimes", "often", "always", "daily",
  "weekly", "monthly", "yearly", "age", "gender", "sex", "weight", "height", "price", "agree",
  "disagree", "neutral", "strongly agree", "strongly disagree", "very", "somewhat", "not at all",
  "low", "medium", "high", "mild", "moderate", "severe", "first", "second", "third", "ja", "nein",
  "sonstige", "andere", "weiss nicht", "oui", "non", "autre", "autres", "si", "otro", "otros", "altro",
]);

/** Words of a file or folder name: letters, or digits that write a code, not generic. */
export function nameWords(text: string): Set<string> {
  return new Set(
    text
      .toLowerCase()
      .split(/[^\p{L}\p{N}]+/u)
      .filter(
        (word) =>
          !GENERIC_WORDS.has(word) &&
          (/^\d+$/.test(word) ? word.length >= 4 && !YEAR.test(word) : word.length >= 3),
      ),
  );
}

/** The words of a document's file name, without its extension, and of its own folder's name. */
function documentWords(document: Record<string, unknown>): Set<string> {
  const name = (documentDisplayName(document) ?? "").split("/").at(-1)!.replace(EXTENSION, "");
  const folder = String(document.folder ?? "").split("/").filter(Boolean).at(-1) ?? "";
  return nameWords(`${name} ${folder}`);
}

interface Candidate {
  id: string;
  fileId: string;
  folder: string;
  dataset: boolean;
  row: Record<string, unknown>;
  words: Set<string>;
}

export function dataTableLinks(dataset: GraphDataset, tables: readonly DataTable[]): DataTableLinks {
  const documents: Candidate[] = dataset.documents.map((row) => ({
    id: String(row.id ?? row.file_id ?? row.document_id ?? ""),
    fileId: String(row.file_id ?? row.id ?? ""),
    folder: String(row.folder ?? ""),
    dataset: row.kind === "dataset",
    row,
    words: documentWords(row),
  }));
  const byFile = new Map(documents.map((document) => [document.fileId, document]));
  // How many folders have each word, and which documents do.
  const folders = new Map<string, Set<string>>();
  const holders = new Map<string, Candidate[]>();
  for (const document of documents) {
    for (const word of document.words) {
      (folders.get(word) ?? folders.set(word, new Set()).get(word)!).add(document.folder || document.id);
      (holders.get(word) ?? holders.set(word, []).get(word)!).push(document);
    }
  }
  const total = Math.max(new Set(documents.map((document) => document.folder || document.id)).size, 1);
  const rarity = (word: string) => Math.log(total / (folders.get(word)?.size ?? 1));

  const linkedDocuments = new Map<string, string[]>();
  for (const table of tables) {
    const own = documents.find((document) => document.id === table.documentId || document.fileId === table.fileId);
    const words = new Set([...(own?.words ?? []), ...nameWords(table.name)]);
    const neighbours = new Set(
      (Array.isArray(own?.row.related_file_ids) ? (own!.row.related_file_ids as unknown[]) : [])
        .map((fileId) => byFile.get(String(fileId))?.id)
        .filter((id): id is string => Boolean(id)),
    );
    const scores = new Map<string, number>();
    for (const word of words) {
      for (const document of holders.get(word) ?? []) scores.set(document.id, (scores.get(document.id) ?? 0) + rarity(word));
    }
    const others = documents.filter((document) => document !== own && !document.dataset);
    let linked = others
      .map((document) => ({ id: document.id, score: scores.get(document.id) ?? 0, neighbour: neighbours.has(document.id) }))
      .filter((document) => document.neighbour || document.score >= LINK_SCORE)
      .sort((a, b) => Number(b.neighbour) - Number(a.neighbour) || b.score - a.score || a.id.localeCompare(b.id))
      .slice(0, MAX_LINKED_DOCUMENTS)
      .map((document) => document.id);
    if (!linked.some((id) => !neighbours.has(id))) {
      linked = [...linked, ...fewFoldersWord(own?.words ?? new Set(), others, folders, total, rarity).filter((id) => !linked.includes(id))];
    }
    linkedDocuments.set(table.id, linked);
  }
  return { documents: linkedDocuments, entities: entityLinks(dataset, tables) };
}

/**
 * In a graph of few folders no shared word is rare enough to link by - a
 * product the graph is mostly about is in most of them - though the table
 * belongs with the documents that name it. A table linked to nothing else is
 * linked by its subject: the rarest word of letters its file and folder are
 * named with (a product, not a study code or a study type; a sheet's name
 * says nothing) - when other documents hold it, some folder lacks it, and
 * few enough documents hold it to be one subject.
 */
function fewFoldersWord(
  words: ReadonlySet<string>,
  others: readonly Candidate[],
  folders: ReadonlyMap<string, ReadonlySet<string>>,
  total: number,
  rarity: (word: string) => number,
): string[] {
  const subject = [...words]
    .filter((word) => /\p{L}/u.test(word))
    .sort((a, b) => rarity(b) - rarity(a) || a.localeCompare(b))[0];
  if (!subject || (folders.get(subject)?.size ?? 0) >= total) return [];
  const ids = others.filter((document) => document.words.has(subject)).map((document) => document.id);
  return ids.length <= MAX_LINKED_DOCUMENTS ? ids.sort() : [];
}

function entityLinks(dataset: GraphDataset, tables: readonly DataTable[]): Map<string, LinkedEntity[]> {
  const labelsByTable = tables.map((table) => ({
    table,
    labels: new Set(
      table.columns
        .flatMap((column) => [
          ...Object.values(column.valueLabels),
          ...(column.type === "text" ? column.profile.top.map(([value]) => value) : []),
          ...(column.label ? [column.label] : []),
        ])
        .map(normalize)
        .filter((label) => label.length >= 3 && !SURVEY_WORDS.has(label)),
    ),
  }));
  // A label several tables use names no one thing of any of them.
  const tablesWith = new Map<string, number>();
  for (const { labels } of labelsByTable) for (const label of labels) tablesWith.set(label, (tablesWith.get(label) ?? 0) + 1);
  const nodes = entityNameIndex(dataset);
  const linked = new Map<string, LinkedEntity[]>();
  for (const { table, labels } of labelsByTable) {
    const named = new Map<string, LinkedEntity & { degree: number }>();
    for (const label of labels) {
      if ((tablesWith.get(label) ?? 0) >= COMMON_LABEL_TABLES && tables.length >= COMMON_LABEL_TABLES) continue;
      for (const node of nodes.get(label) ?? []) named.set(node.id, node);
    }
    // The best-connected first: a product before a passing mention.
    const ranked = [...named.values()].sort((a, b) => b.degree - a.degree || a.name.localeCompare(b.name));
    linked.set(table.id, ranked.slice(0, MAX_LINKED_ENTITIES).map(({ id, name, type }) => ({ id, name, type })));
  }
  return linked;
}

function entityNameIndex(dataset: GraphDataset): Map<string, (LinkedEntity & { degree: number })[]> {
  const index = new Map<string, (LinkedEntity & { degree: number })[]>();
  for (const node of dataset.nodes) {
    const entity = { id: String(node.id ?? ""), name: nodeName(node), type: nodeType(node), degree: Number(node.degree ?? node.mention_count ?? 0) || 0 };
    const aliases = Array.isArray(node.aliases) ? node.aliases.map(String) : [];
    for (const name of [entity.name, ...aliases]) {
      const key = normalize(name);
      // A short name ("UK", "AD") matches too many words of a label to stand alone.
      if (key.length < 3 || SURVEY_WORDS.has(key)) continue;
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

// Keys of a tool's output that list documents a step only considered, not read.
const CONSIDERED_KEYS = new Set(["selection", "candidates", "candidateIds", "unread", "skipped", "availableDocuments"]);

/**
 * The documents a tool's output shows were read or cited: the ids it gives
 * as `documentId` or `documentIds`, outside lists of documents it only
 * considered.
 */
export function documentsRead(output: unknown, into = new Set<string>(), depth = 0): Set<string> {
  if (depth > 8 || output === null || typeof output !== "object") return into;
  if (Array.isArray(output)) {
    for (const item of output) documentsRead(item, into, depth + 1);
    return into;
  }
  for (const [key, value] of Object.entries(output as Record<string, unknown>)) {
    if (CONSIDERED_KEYS.has(key)) continue;
    if (key === "documentId" && typeof value === "string") into.add(value);
    else if (key === "documentIds" && Array.isArray(value)) for (const id of value) if (typeof id === "string") into.add(id);
    else documentsRead(value, into, depth + 1);
  }
  return into;
}

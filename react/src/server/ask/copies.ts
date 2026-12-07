/**
 * Documents filed more than once: the same report saved in a second folder or
 * under a second name. Each copy is a document of the graph in its own right,
 * read and carded on its own, so without this a count of reports counts it
 * twice, a ranking of agencies credits it twice, and a reading of the
 * documents one by one reads it twice.
 *
 * Copies are found in the text the graph already holds - its chunks - so a
 * graph built before this knew of copies has them found too. Two documents
 * are copies when all but a line or so in a hundred of the larger one's
 * distinct lines are lines of the other as well. Lines rather than chunks are
 * compared: a chunk's text changes with any line in it, and two parses of one
 * file differ in a few lines on many pages - the file's own location, and the
 * reader model's description of each picture, worded afresh at each reading -
 * which leaves copies sharing as few as four in five of their chunks. Those lines are
 * left out, since they say where a file is and how a picture was read, not
 * what the document says.
 *
 * Near is not the same. Across collections of reports, sheets and
 * certificates, documents that were one file agreed on all their lines but a
 * few in a thousand, while the next edition of a report, a month's update of
 * a sheet or next year's contract on one template agreed on up to 98 lines in
 * a hundred: each is a document of its own. Between the two, a file saved
 * again with a line or two changed is taken for a copy, and how many lines
 * differ is kept, so whoever reads the mark can tell.
 */

import type { GraphDataset } from "../protocol/schema";
import { chunkOffsets, chunkText } from "./passages";
import { loadedDataset } from "./scope";
import { asNumber, asString } from "./score";

/** The share of the larger document's distinct lines that its copy must hold too. */
export const COPY_SHARED_LINES = 0.99;
/**
 * The least text, in characters of distinct lines, a document must hold
 * before it is compared: a page or two of letterhead or a scan with almost no
 * text matches others of its kind without being one document with them.
 */
export const COPY_MIN_CHARACTERS = 300;

/**
 * The lines a parse writes of its own rather than the document's, in lower
 * case: where the file sits, and how the reader model described a picture.
 */
const UNCOMPARED_LINE_STARTS = ["location: ", "folder: ", "file: ", "figure ("];

/** Documents that hold one text. */
export interface CopyGroup {
  /** Two or more, in the graph's order of documents. */
  documentIds: readonly string[];
  /** The most lines in which one of them differs from the first: 0 when they hold exactly the same text. */
  differingLines: number;
}

export interface DocumentCopies {
  groups: readonly CopyGroup[];
  /** Per document filed more than once, its group. */
  groupOf: ReadonlyMap<string, CopyGroup>;
}

const NO_COPIES: DocumentCopies = { groups: [], groupOf: new Map() };
const found = new WeakMap<GraphDataset, DocumentCopies>();

/**
 * Which of the graph's documents are copies of one another. Found once over
 * the graph as loaded; a scoped graph has the sets narrowed to its documents.
 */
export function documentCopies(dataset: GraphDataset): DocumentCopies {
  const cached = found.get(dataset);
  if (cached) return cached;
  const loaded = loadedDataset(dataset);
  let copies = found.get(loaded);
  if (!copies) {
    copies = findCopies(loaded);
    found.set(loaded, copies);
  }
  if (loaded !== dataset) {
    const kept = new Set(dataset.documents.map(documentIdOfRow));
    copies = grouped(copies.groups.map((group) => ({ ...group, documentIds: group.documentIds.filter((id) => kept.has(id)) })));
    found.set(dataset, copies);
  }
  return copies;
}

/** A document's own id, as the catalogue gives it. */
function documentIdOfRow(row: Record<string, unknown>): string {
  return asString(row.id ?? row.file_id);
}

function grouped(sets: readonly CopyGroup[]): DocumentCopies {
  const groups = sets.filter((group) => group.documentIds.length > 1);
  if (!groups.length) return NO_COPIES;
  const groupOf = new Map<string, CopyGroup>();
  for (const group of groups) for (const id of group.documentIds) groupOf.set(id, group);
  return { groups, groupOf };
}

function findCopies(dataset: GraphDataset): DocumentCopies {
  const documentIds = dataset.documents.map(documentIdOfRow);
  const ordinal = new Map<string, number>();
  dataset.documents.forEach((row, position) => {
    for (const id of [row.id, row.document_id, row.file_id]) {
      if (id != null && !ordinal.has(String(id))) ordinal.set(String(id), position);
    }
  });
  const lines = documentLines(dataset, ordinal, documentIds.length);
  // Only documents with text enough to tell them apart are compared.
  const compared = lines.flatMap((document, position) => (document && document.characters >= COPY_MIN_CHARACTERS ? [position] : []));
  if (compared.length < 2) return NO_COPIES;
  const sets = compared.map((position) => lines[position]!.hashes);
  const lookup = new Map<number, Set<number>>();
  const shared = (left: number, right: number) => {
    const [few, many] = sets[left]!.length <= sets[right]!.length ? [left, right] : [right, left];
    let other = lookup.get(many);
    if (!other) lookup.set(many, (other = new Set(sets[many])));
    let count = 0;
    for (const hash of sets[few]!) if (other.has(hash)) count += 1;
    return count;
  };
  const pairs = similarPairs(sets, shared);
  if (!pairs.length) return NO_COPIES;
  // Copies of a copy are one set.
  const parent = compared.map((_, index) => index);
  const root = (index: number): number => {
    while (parent[index] !== index) index = parent[index] = parent[parent[index]!]!;
    return index;
  };
  for (const [left, right] of pairs) {
    const a = root(left);
    const b = root(right);
    if (a !== b) parent[Math.max(a, b)] = Math.min(a, b);
  }
  const members = new Map<number, number[]>();
  for (const index of new Set(pairs.flat())) {
    const group = members.get(root(index));
    if (group) group.push(index);
    else members.set(root(index), [index]);
  }
  for (const group of members.values()) group.sort((left, right) => left - right);
  return grouped(
    [...members.values()].map((group) => ({
      documentIds: group.map((index) => documentIds[compared[index]!]!),
      differingLines: Math.max(
        0,
        ...group.slice(1).map((index) => Math.max(sets[index]!.length, sets[group[0]!]!.length) - shared(group[0]!, index)),
      ),
    })),
  );
}

interface DocumentLines {
  /** The document's distinct lines, each as a hash. */
  hashes: Float64Array;
  /** How much text those lines hold. */
  characters: number;
}

/**
 * Each document's distinct lines, hashed, from its chunks in reading order.
 * Chunks of a page may overlap and may end inside a line; where their offsets
 * say so, a chunk adds only the text after its predecessor's, so a line cut
 * between two chunks is read whole.
 */
function documentLines(dataset: GraphDataset, ordinal: ReadonlyMap<string, number>, size: number): (DocumentLines | null)[] {
  const chunksOf: Record<string, unknown>[][] = Array.from({ length: size }, () => []);
  for (const chunk of dataset.chunks) {
    const position = ordinal.get(asString(chunk.document_id ?? chunk.file_id));
    if (position != null) chunksOf[position]!.push(chunk);
  }
  return chunksOf.map((chunks) => {
    if (!chunks.length) return null;
    chunks.sort((left, right) => asNumber(left.chunk_index, 0) - asNumber(right.chunk_index, 0));
    let text = "";
    let previous: Record<string, unknown> | null = null;
    for (const chunk of chunks) {
      const content = chunkText(chunk);
      const before = previous ? chunkOffsets(previous) : null;
      const here = chunkOffsets(chunk);
      const samePage = previous != null && asNumber(previous.page_number, Number.NaN) === asNumber(chunk.page_number, Number.NaN);
      if (before && here && samePage && here.start <= before.end) {
        text += content.slice(before.end - here.start);
      } else {
        text += `\n${content}`;
      }
      previous = chunk;
    }
    return lineHashes(text);
  });
}

/**
 * A text's distinct lines, each as a number, and how many characters they
 * hold. A line is compared in lower case with its runs of white space as one
 * space. It is hashed as it is read rather than cut out first: a large graph
 * has a million lines, and a string made for each costs more than the rest.
 */
function lineHashes(text: string): DocumentLines {
  const lower = text.toLowerCase();
  const hashes = new Set<number>();
  let characters = 0;
  for (let start = 0; start < lower.length; ) {
    let end = lower.indexOf("\n", start);
    if (end < 0) end = lower.length;
    let at = start;
    while (at < end && isSpace(lower.charCodeAt(at))) at += 1;
    if (at < end && !UNCOMPARED_LINE_STARTS.some((prefix) => lower.startsWith(prefix, at))) {
      // Two 32-bit FNV-1a hashes, the second mixed differently, as one number below 2^53.
      let first = 0x811c9dc5;
      let second = 0x4adf9b28;
      let length = 0;
      let space = false;
      for (; at < end; at += 1) {
        const code = lower.charCodeAt(at);
        if ((code <= 32 || code >= 0x7f) && isSpace(code)) {
          space = true;
          continue;
        }
        if (space) {
          first = Math.imul(first ^ 0x20, 0x01000193);
          second = Math.imul(second ^ 0x20, 0x01000193) ^ (second >>> 15);
          length += 1;
          space = false;
        }
        first = Math.imul(first ^ code, 0x01000193);
        second = Math.imul(second ^ code, 0x01000193) ^ (second >>> 15);
        length += 1;
      }
      const hash = (first >>> 0) * 0x200000 + ((second >>> 0) & 0x1fffff);
      if (!hashes.has(hash)) {
        hashes.add(hash);
        characters += length;
      }
    }
    start = end + 1;
  }
  return { hashes: Float64Array.from(hashes), characters };
}

/** White space as a regular expression's \s matches it. */
function isSpace(code: number): boolean {
  return code <= 32
    ? code === 32 || (code >= 9 && code <= 13)
    : code === 0xa0 || code === 0x1680 || (code >= 0x2000 && code <= 0x200a) || code === 0x2028 || code === 0x2029 ||
        code === 0x202f || code === 0x205f || code === 0x3000 || code === 0xfeff;
}

/** The lines of the larger of two documents of these sizes that the other must hold too. */
function linesNeeded(larger: number): number {
  return Math.ceil(COPY_SHARED_LINES * larger - 1e-9);
}

/**
 * The pairs of line sets that hold all but a few of each other's lines.
 *
 * Comparing every pair would cost the square of the documents. Two sets that
 * share all but k of the larger one's lines must share one of the k + 1 lines
 * each holds that the fewest documents hold - its rarest lines, by a single
 * order of all lines - so only the pairs that share one of those are compared
 * (prefix filtering). At this threshold that is about one line in a hundred.
 */
function similarPairs(sets: readonly Float64Array[], shared: (left: number, right: number) => number): [number, number][] {
  const frequency = new Map<number, number>();
  for (const set of sets) for (const hash of set) frequency.set(hash, (frequency.get(hash) ?? 0) + 1);
  const postings = new Map<number, number[]>();
  sets.forEach((set, index) => {
    for (const hash of rarest(set, frequency, set.length - linesNeeded(set.length) + 1)) {
      const posting = postings.get(hash);
      if (posting) posting.push(index);
      else postings.set(hash, [index]);
    }
  });
  const seen = new Set<number>();
  const pairs: [number, number][] = [];
  for (const posting of postings.values()) {
    for (let i = 0; i < posting.length; i += 1) {
      for (let j = i + 1; j < posting.length; j += 1) {
        const left = posting[i]!;
        const right = posting[j]!;
        const key = left * sets.length + right;
        if (seen.has(key)) continue;
        seen.add(key);
        const larger = Math.max(sets[left]!.length, sets[right]!.length);
        const smaller = Math.min(sets[left]!.length, sets[right]!.length);
        const needed = linesNeeded(larger);
        if (smaller >= needed && shared(left, right) >= needed) pairs.push([left, right]);
      }
    }
  }
  return pairs;
}

/**
 * The given number of a set's lines that the fewest sets hold, lines held
 * equally often taken by their hash, so every set is cut by one order. Only
 * the lines at the frequency where the count is reached are sorted.
 */
function rarest(set: Float64Array, frequency: ReadonlyMap<number, number>, count: number): number[] {
  const held = Uint32Array.from(set, (hash) => frequency.get(hash)!);
  const limit = Uint32Array.from(held).sort()[count - 1]!;
  const rarer: number[] = [];
  const tied: number[] = [];
  set.forEach((hash, at) => {
    if (held[at]! < limit) rarer.push(hash);
    else if (held[at] === limit) tied.push(hash);
  });
  return [...rarer, ...Float64Array.from(tied).sort().subarray(0, count - rarer.length)];
}

/** A file of a document filed more than once, as a listing names it. */
export interface CopyFile {
  documentId: string;
  name: string;
  folder: string | null;
}

/** A document's other files on one line: where they are, and that they hold its text. */
export function renderCopies(files: readonly CopyFile[], differingLines: number): string {
  const named = files.map((file) => `${file.name} (${file.documentId})${file.folder ? ` [folder ${file.folder}]` : ""}`);
  const same = differingLines === 0 ? "the same text" : `the same text but for ${differingLines} line${differingLines === 1 ? "" : "s"}`;
  return `Also filed as ${named.join("; ")} - ${same}: one document, to count once and cite from either file.`;
}

import { open } from "node:fs/promises";
import type { SourceObject } from "./protocol/schema";

export interface PiiHit {
  source: string;
  kind: "email" | "ssn" | "passport" | "national_id" | "card";
  snippet: string;
}

const PATTERNS: Array<{ kind: PiiHit["kind"]; regex: RegExp }> = [
  { kind: "email", regex: /\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/i },
  { kind: "ssn", regex: /\b\d{3}-\d{2}-\d{4}\b/ },
  { kind: "passport", regex: /\bpassport[:\s-]*[A-Z0-9]{6,9}\b/i },
  { kind: "national_id", regex: /\b(national id|nid)[:\s-]*[A-Z0-9]{6,}\b/i },
  { kind: "card", regex: /\b(?:\d{4}[- ]?){3}\d{4}\b/ },
];

/** How many objects a scan looks at, and how much of each file's text. */
const SCANNED_OBJECTS = 40;
const SCANNED_CHARACTERS = 4000;
/** Enough bytes for the scanned characters at UTF-8's widest, four bytes each. */
const SCANNED_BYTES = SCANNED_CHARACTERS * 4;

export async function scanPii(objects: readonly SourceObject[]): Promise<PiiHit[]> {
  const scanned = objects.slice(0, SCANNED_OBJECTS);
  // Only each file's opening is read, all at once; hits keep the listing's order.
  const texts = await Promise.all(scanned.map((object) => openingText(object)));
  const hits: PiiHit[] = [];
  scanned.forEach((object, index) => {
    collectHits(object.name, object.uri, hits);
    const text = texts[index];
    if (text !== null) {
      collectHits(text.slice(0, SCANNED_CHARACTERS), object.uri, hits);
    }
  });
  return uniqueHits(hits);
}

/** The start of a text file on this host, or null for anything else. */
async function openingText(object: SourceObject): Promise<string | null> {
  const filePath = filePathFromUri(object.uri);
  if (!filePath || !isTextSource(filePath, object.name)) {
    return null;
  }
  try {
    const file = await open(/*turbopackIgnore: true*/ filePath, "r");
    try {
      const buffer = Buffer.alloc(SCANNED_BYTES);
      const { bytesRead } = await file.read(buffer, 0, SCANNED_BYTES, 0);
      return buffer.subarray(0, bytesRead).toString("utf8");
    } finally {
      await file.close();
    }
  } catch {
    // Object listing is enough when the file is not on this host.
    return null;
  }
}

export function scanText(text: string, source: string): PiiHit[] {
  const hits: PiiHit[] = [];
  collectHits(text, source, hits);
  return uniqueHits(hits);
}

function collectHits(text: string, source: string, hits: PiiHit[]): void {
  for (const pattern of PATTERNS) {
    const match = text.match(pattern.regex);
    if (match) {
      hits.push({ source, kind: pattern.kind, snippet: match[0] });
    }
  }
}

function uniqueHits(hits: PiiHit[]): PiiHit[] {
  const seen = new Set<string>();
  return hits.filter((hit) => {
    const key = `${hit.source}:${hit.kind}:${hit.snippet}`;
    if (seen.has(key)) {
      return false;
    }
    seen.add(key);
    return true;
  });
}

function filePathFromUri(uri: string): string | null {
  if (uri.startsWith("file://")) {
    return decodeURIComponent(uri.replace(/^file:\/\//, "").replace(/^\/([A-Za-z]:)/, "$1"));
  }
  if (uri.startsWith("/") || uri.startsWith("data/")) {
    return uri;
  }
  return null;
}

const TEXT_SUFFIXES = new Set([".md", ".txt", ".json", ".csv", ".html", ".xml", ".yml", ".yaml"]);

function isTextSource(filePath: string, name: string): boolean {
  const ext = filePath.slice(filePath.lastIndexOf(".")).toLowerCase() || name.slice(name.lastIndexOf(".")).toLowerCase();
  return TEXT_SUFFIXES.has(ext);
}

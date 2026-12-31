/**
 * An answer's statements, each with its place in the text, so one of them can
 * be corrected or taken out while every other word stays as it was written.
 */

export interface Statement {
  /** The line it stands on, and where on it. */
  line: number;
  start: number;
  end: number;
  text: string;
  /** The heading it stands under, and the statement before it there. */
  heading: string;
  before: string;
}

/** What happens to a statement, by its position in the list: null takes it out. */
export type Changes = ReadonlyMap<number, string | null>;

const HEADING = /^\s*#{1,6}\s+(.*)$/;
const MARKER = /^\s*(?:(?:[-*+]|\d+[.)])\s+|>\s*)*/;
const TABLE_RULE = /^\s*\|(?:\s*:?-{3,}:?\s*\|)+\s*$/;
const SENTENCE_END = /[.!?]["”’)*\]]*\s+(?=[\p{Lu}\d*"“(])/gu;
// "vs. Alpha", "e.g. Alpha", "No. 3", "J. Doe": a full stop that ends no sentence.
const ABBREVIATED = /(?:^|[\s("“])(?:\p{L}{1,3}|\p{L}\.\p{L}|approx|incl|resp|Prof)\.$/u;
// Shorter than this says nothing on its own: a label, a number, "Yes."
const MIN_CHARACTERS = 25;

export function statementsOf(answer: string): Statement[] {
  const lines = answer.split("\n");
  const found: Statement[] = [];
  let heading = "";
  let before = "";
  lines.forEach((line, at) => {
    const head = HEADING.exec(line);
    if (head) {
      heading = head[1]!.trim();
      before = "";
      return;
    }
    const add = (start: number, end: number) => {
      const text = line.slice(start, end).trim();
      if (text.length < MIN_CHARACTERS) return;
      const from = start + line.slice(start, end).indexOf(text);
      found.push({ line: at, start: from, end: from + text.length, text, heading, before });
      before = text;
    };
    if (line.trimStart().startsWith("|")) {
      // A table's header names its columns, and its rule says nothing.
      if (!TABLE_RULE.test(line) && !TABLE_RULE.test(lines[at + 1] ?? "")) add(0, line.length);
      return;
    }
    let start = MARKER.exec(line)![0].length;
    for (const match of line.matchAll(SENTENCE_END)) {
      const end = match.index + match[0].trimEnd().length;
      if (end <= start) continue;
      const part = line.slice(start, end);
      if (ABBREVIATED.test(part) || openIn(part) || end - start < MIN_CHARACTERS) continue;
      add(start, end);
      start = match.index + match[0].length;
    }
    add(start, line.length);
  });
  return found;
}

/** Whether a bracket or an emphasis opened in the text is still open at its end. */
function openIn(text: string): boolean {
  const count = (pattern: RegExp) => text.match(pattern)?.length ?? 0;
  return count(/\*\*/g) % 2 === 1 || count(/\(/g) > count(/\)/g) || count(/[“]/g) > count(/[”]/g);
}

/** Whether a statement only leads into what follows it: "The findings were:". */
export function leadsIn(statement: Statement): boolean {
  return /:\s*\**\s*$/.test(statement.text);
}

/**
 * The answer with its changes made. A heading, a table's header or a line that
 * leads into a list goes with the last of what it stood over, and a line that
 * leads into something kept is kept.
 */
export function withChanges(answer: string, statements: readonly Statement[], changes: Changes): string {
  if (changes.size === 0) return answer;
  const lines: Array<string | null> = answer.split("\n");
  const original = answer.split("\n");
  const touched = new Set<number>();
  for (let at = statements.length - 1; at >= 0; at -= 1) {
    if (!changes.has(at)) continue;
    const { line, start, end } = statements[at]!;
    const now = changes.get(at) ?? null;
    if (now === null && leadsIn(statements[at]!)) continue;
    const text = lines[line]!;
    lines[line] = text.slice(0, start) + (now ?? "") + (now === null ? text.slice(end).trimStart() : text.slice(end));
    touched.add(line);
  }
  for (const line of touched) {
    const text = lines[line]!;
    if (!text.slice(MARKER.exec(text)![0].length).trim()) lines[line] = null;
    else lines[line] = text.trimEnd();
  }
  const level = (at: number) => /^\s*(#{1,6})\s/.exec(original[at]!)?.[1]!.length ?? 0;
  const isHeader = (at: number) => original[at]!.trimStart().startsWith("|") && TABLE_RULE.test(original[at + 1] ?? "");
  // From the end, so a heading goes once everything under it has gone.
  for (let at = lines.length - 1; at >= 0; at -= 1) {
    if (lines[at] === null || !original[at]!.trim()) continue;
    const over = level(at) ? sectionEnd(original, at, level) : isHeader(at) ? tableEnd(original, at) : /:\s*\**\s*$/.test(lines[at]!) ? listEnd(original, at) : at;
    const under = Array.from({ length: over - at }, (_, step) => at + 1 + step).filter((line) => original[line]!.trim() && !TABLE_RULE.test(original[line]!));
    if (under.length && under.every((line) => lines[line] === null)) {
      lines[at] = null;
      if (isHeader(at)) lines[at + 1] = null;
    }
  }
  return lines
    .filter((line): line is string => line !== null)
    .join("\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function sectionEnd(lines: readonly string[], at: number, level: (at: number) => number): number {
  let end = at;
  while (end + 1 < lines.length && !(level(end + 1) && level(end + 1) <= level(at))) end += 1;
  return end;
}

function tableEnd(lines: readonly string[], at: number): number {
  let end = at;
  while (lines[end + 1]?.trimStart().startsWith("|")) end += 1;
  return end;
}

/** The last line of the list or table that follows a line, over one blank line at most. */
function listEnd(lines: readonly string[], at: number): number {
  const listed = (line: string | undefined) => Boolean(line && /^\s*(?:[-*+]|\d+[.)]|\|)\s?/.test(line) && !/^\s*\*\*/.test(line));
  let end = at;
  let next = lines[at + 1]?.trim() === "" ? at + 2 : at + 1;
  while (listed(lines[next])) {
    end = next;
    next += 1;
  }
  return end;
}

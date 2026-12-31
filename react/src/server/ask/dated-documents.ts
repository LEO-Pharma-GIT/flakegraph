import type { GraphDataset } from "../protocol/schema";
import { documentRecords } from "./card-record";
import { searchPassages, type PassageSearchOptions } from "./passages";

/**
 * The documents a question describes by their date.
 *
 * "What did the site visits of May 2031 find?" names its source by when it is
 * from. Search weighs words, and a report of another month on the same subject
 * outranks the notes themselves, whose text may never say the month. The
 * catalogue records each document's date, so when none of the documents chosen
 * is from a month the question names, those that are get read as well.
 */

/** Read besides the documents chosen: enough for a month's likely sources, few enough to cost little. */
export const DATED_DOCUMENTS = 5;

const MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
const MONTH = "(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)";
const NAMED_MONTH = new RegExp(`(?<![\\p{L}])${MONTH}\\.?[\\s,'’-]*(?:\\d{1,2}(?:st|nd|rd|th)?[\\s,]+)?((?:19|20)\\d\\d)(?!\\d)`, "giu");

/** The months a question names, as a record's date writes them: "2031-05". */
export function monthsNamed(question: string): Set<string> {
  const months = new Set<string>();
  for (const [, month, year] of question.matchAll(NAMED_MONTH)) {
    months.add(`${year}-${String(MONTHS.indexOf(month!.slice(0, 3).toLowerCase()) + 1).padStart(2, "0")}`);
  }
  return months;
}

/**
 * The documents of the months the question names that best match it, when none
 * of those chosen is of one of them; none when the question names no month.
 */
export async function datedDocuments(
  dataset: GraphDataset,
  question: string,
  chosen: readonly string[],
  options: Pick<PassageSearchOptions, "query" | "chunkIds" | "embedding" | "abortSignal"> & { available: ReadonlySet<string> },
): Promise<string[]> {
  const months = monthsNamed(question);
  if (months.size === 0) return [];
  const records = documentRecords(dataset);
  const ofMonth = (documentId: string) => months.has(records.get(documentId)?.date.slice(0, 7) ?? "");
  if (chosen.some(ofMonth)) return [];
  const { available, ...search } = options;
  const documentIds = [...available].filter(ofMonth);
  if (documentIds.length <= DATED_DOCUMENTS) return documentIds;
  const { passages } = await searchPassages(dataset, { ...search, documentIds, topK: DATED_DOCUMENTS * 6 });
  return [...new Set(passages.map((passage) => passage.documentId))].slice(0, DATED_DOCUMENTS);
}

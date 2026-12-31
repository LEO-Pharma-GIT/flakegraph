import type { GraphDataset } from "../protocol/schema";
import { searchForAbsences } from "./absence-search";
import { checkAnswer } from "./answer-check";
import type { StudyFinding } from "./per-document";
import { checkStatements, checkStudies, type CheckedStatements } from "./statement-check";
import type { AskScope } from "./types";

/** What checking an answer did, for tracing. */
export interface CheckedAnswer extends Omit<CheckedStatements, "answer"> {
  answer: string;
  /** The findings listed after it, checked alike. */
  studies: StudyFinding[];
  /** Whether the check of the whole answer changed it. */
  revised: boolean;
  /** What searching for what the answer said was missing found. */
  searchedAgain: string | null;
}

/** The ids of the documents a tool output showed the writer: those read one by one, and those of the passages found. */
export function documentsShown(output: unknown): string[] {
  if (!output || typeof output !== "object") return [];
  const { studies, passages } = output as { studies?: unknown; passages?: unknown };
  return [studies, passages]
    .flatMap((list) => (Array.isArray(list) ? list : []))
    .flatMap((item) => (item && typeof item === "object" && typeof (item as { documentId?: unknown }).documentId === "string" ? [(item as { documentId: string }).documentId] : []));
}

/**
 * An answer written from documents read one by one, as it is given: what it
 * says is missing searched for once more, the whole of it checked against its
 * evidence, then each statement against the pages closest to it. The findings
 * listed after it are checked meanwhile.
 */
export async function checkedAnswer(args: {
  dataset: GraphDataset;
  question: string;
  answer: string;
  evidence: readonly string[];
  studies: readonly StudyFinding[];
  documentIds: ReadonlySet<string>;
  scope?: AskScope;
  signal?: AbortSignal;
}): Promise<CheckedAnswer> {
  const { dataset, question, evidence, documentIds, scope, signal } = args;
  const listing = checkStudies({ dataset, question, evidence, documentIds, scope, signal }, args.studies);
  const answering = async () => {
    const searchedAgain = await searchForAbsences({ dataset, question, answer: args.answer, scope, signal });
    const checked = await checkAnswer({ question, answer: args.answer, evidence, searchedAgain, signal });
    const result = await checkStatements({ dataset, question, answer: checked, evidence: searchedAgain ? [...evidence, searchedAgain] : evidence, documentIds, scope, signal });
    return { ...result, answer: result.answer.trim(), revised: checked !== args.answer, searchedAgain };
  };
  const [answer, studies] = await Promise.all([answering(), listing]);
  return { ...answer, studies };
}

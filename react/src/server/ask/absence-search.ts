import type { GraphDataset } from "../protocol/schema";
import { absencesIn } from "./absence-check";
import { errorMessage } from "./errors";
import { searchPassages, type PassageHit } from "./passages";
import { scopedChunkIds } from "./scope";
import type { AskScope } from "./types";

/**
 * What an answer says is missing, searched for once more before it is given.
 *
 * "No document states the date" is written from the documents chosen for the
 * question as a whole and from the facts their readings brought back. A
 * document that mentions the date in passing may not have been chosen, and a
 * reading may have passed over a line it was shown. The sentence itself says
 * exactly what is missing, so it finds such a passage where the question did
 * not. What is found goes to the answer's check (answer-check.ts), which
 * corrects the sentence or lets it stand.
 */

const PASSAGES_PER_ABSENCE = 5;
// With a reranker, a passage below this has nothing to do with what is missing.
const MIN_SCORE = 0.3;
const MAX_PASSAGE_CHARACTERS = 2_500;

export async function searchForAbsences(args: {
  dataset: GraphDataset;
  question: string;
  answer: string;
  scope?: AskScope;
  signal?: AbortSignal;
}): Promise<string | null> {
  const absences = absencesIn(args.answer);
  if (!absences.length || args.dataset.chunks.length === 0) return null;
  try {
    const chunkIds = scopedChunkIds(args.dataset, args.scope);
    const results = await Promise.all(
      absences.map(({ query }) =>
        searchPassages(args.dataset, {
          query: `${args.question}\n${query}`,
          topK: PASSAGES_PER_ABSENCE,
          minScore: MIN_SCORE,
          documentIds: args.scope?.documentIds?.length ? args.scope.documentIds : undefined,
          chunkIds,
          abortSignal: args.signal,
        }),
      ),
    );
    const shown = new Set<string>();
    const blocks = results.flatMap(({ passages }, at) => {
      const fresh = passages.filter((passage) => !shown.has(passage.chunkId) && Boolean(shown.add(passage.chunkId)));
      return fresh.length ? [`The answer says: "${absences[at]!.said}"\n${fresh.map(passageLine).join("\n")}`] : [];
    });
    return blocks.length ? blocks.join("\n\n") : null;
  } catch (error) {
    args.signal?.throwIfAborted();
    console.warn(`Ask: what the answer says is missing could not be searched again: ${errorMessage(error)}`);
    return null;
  }
}

function passageLine(passage: PassageHit): string {
  const page = passage.pageNumber != null ? ` p${passage.pageNumber}` : "";
  const section = passage.sectionPath.length ? ` (${passage.sectionPath.join(" > ")})` : "";
  return `- ${passage.documentName}${page}${section}: ${passage.text.slice(0, MAX_PASSAGE_CHARACTERS)}`;
}

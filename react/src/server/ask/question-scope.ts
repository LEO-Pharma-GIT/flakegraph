import { generateText, jsonSchema, Output, zodSchema } from "ai";
import { z } from "zod";
import { errorMessage } from "./errors";
import { ORGANIZATION_ROLES, type OrganizationRole } from "./card-record";
import { resolveAskModel } from "./model";

/**
 * What a question asks about, decided once before any search.
 *
 * Whether an answer must account for many documents is not something to leave
 * to the answering model: left to choose, it reads them one by one in about a
 * third of the questions that need it and summarises a few top search hits in
 * the rest. A short structured call settles it up front, and also lists what
 * the question takes for granted, so each document can be checked against
 * those assumptions and a false one corrected rather than answered.
 */

export const QUESTION_SCOPES = ["one_document", "several_documents", "collection", "other"] as const;
export type QuestionScopeKind = (typeof QUESTION_SCOPES)[number];

export interface QuestionScope {
  scope: QuestionScopeKind;
  /** What the question presupposes to be true, each as a short statement. */
  assumptions: string[];
  /** Whether the question counts things (how many, which and how many). */
  counts: boolean;
  /** The specific things the question is about, as it names them: products, companies, agencies, conditions, groups, methods. */
  entities: string[];
  /** The distinct parts a complete answer covers - each thing, group, place, time, side of a comparison or quantity asked about. */
  aspects: string[];
  /** What the question asks, worded as the documents themselves might word it, for searching each document. */
  phrasings: string[];
  /** Conditions on the documents themselves the question sets, for filtering their card records. */
  filter: QuestionFilter;
}

/** What a question says about which documents it means: who prepared them, for whom, where, when, whom they sampled. */
export interface QuestionFilter {
  organizations: string[];
  role: OrganizationRole | null;
  places: string[];
  fromYear: number | null;
  toYear: number | null;
  samples: string[];
}

export const EMPTY_FILTER: QuestionFilter = {
  organizations: [],
  role: null,
  places: [],
  fromYear: null,
  toYear: null,
  samples: [],
};

// A question the classifier gives up on is treated as "other" - not read
// document by document, its assumptions unchecked - so it waits for a busy engine.
export const QUESTION_SCOPE_TIMEOUT_MS = 10 * 60_000;
// Room for every field: a reply cut short fails its schema and the question is treated as "other".
const QUESTION_SCOPE_MAX_OUTPUT_TOKENS = 1_600;
const MAX_ASSUMPTIONS = 5;
const MAX_ASSUMPTION_CHARACTERS = 240;
const MAX_ENTITIES = 8;
const MAX_NAME_CHARACTERS = 120;
const MAX_ASPECTS = 6;
const MAX_PHRASINGS = 3;
const MAX_ASPECT_CHARACTERS = 160;

const names = (count: number) => z.array(z.string().max(MAX_NAME_CHARACTERS)).max(count);
// What the model is asked for: every field required, as strict structured
// outputs (OpenAI, Azure) insist, which refuse a schema with optional fields.
const ScopeSchema = z.object({
  scope: z.enum(QUESTION_SCOPES),
  assumptions: z.array(z.string().max(MAX_ASSUMPTION_CHARACTERS)).max(MAX_ASSUMPTIONS),
  counts: z.boolean(),
  entities: names(MAX_ENTITIES),
  aspects: z.array(z.string().max(MAX_ASPECT_CHARACTERS)).max(MAX_ASPECTS),
  phrasings: z.array(z.string().max(MAX_ASPECT_CHARACTERS)).max(MAX_PHRASINGS),
  filter: z.object({
    organizations: names(5),
    role: z.enum([...ORGANIZATION_ROLES, "any"]),
    places: names(8),
    from_year: z.number().int().nullable(),
    to_year: z.number().int().nullable(),
    samples: names(5),
  }),
});

// What is accepted: a model that leaves out the entities, aspects or filter
// still classifies the question, and one that lists more or longer items than
// asked has them cut to the limits - a seventh aspect of a question with many
// parts must not cost it its whole classification.
const kept = (count: number, characters: number) =>
  z.array(z.string()).transform((items) => items.slice(0, count).map((item) => item.slice(0, characters)));
const ScopeReply = ScopeSchema.extend({
  assumptions: kept(MAX_ASSUMPTIONS, MAX_ASSUMPTION_CHARACTERS),
  entities: kept(MAX_ENTITIES, MAX_NAME_CHARACTERS).optional(),
  aspects: kept(MAX_ASPECTS, MAX_ASPECT_CHARACTERS).optional(),
  phrasings: kept(MAX_PHRASINGS, MAX_ASPECT_CHARACTERS).optional(),
  filter: ScopeSchema.shape.filter
    .extend({ organizations: kept(5, MAX_NAME_CHARACTERS), places: kept(8, MAX_NAME_CHARACTERS), samples: kept(5, MAX_NAME_CHARACTERS) })
    .partial()
    .optional(),
});

export const SCOPE_OUTPUT = jsonSchema<z.infer<typeof ScopeReply>>(() => zodSchema(ScopeSchema).jsonSchema, {
  validate: (value) => {
    const parsed = ScopeReply.safeParse(value);
    return parsed.success ? { success: true, value: parsed.data } : { success: false, error: parsed.error };
  },
});

const SYSTEM = `You classify one question asked of a collection of documents, before it is answered.

scope:
- one_document: it is about one document, study, report or case, named or described - by its title, subject, maker, date or markets - also when it compares groups of people within it.
- several_documents: the answer must combine or compare what several documents say - across studies, markets, waves, products or years - or list the ones that say something.
- collection: it is about the collection as a whole - which documents cover something, how many do, what they have in common.
- other: anything else, such as a definition.

assumptions: what the question takes for granted that a document's own content could contradict - that a study it names included some group, covered some place or time, used some method, found some result - each as one short plain statement. Leave out that documents or studies on something exist and what the collection as a whole holds: the answer shows that, and no one document can contradict it. Leave out what it merely asks. Return none when it assumes nothing specific.

counts: true when the question asks how many, or for a number of things to be listed and counted.

entities: the specific things the question is about, each as it names them and in its own words: products and brands, active ingredients, companies, agencies, conditions, patient or professional groups, methods or tools. Leave out generic words such as study, report, research, patients or market. Empty when it names nothing specific.

phrasings: up to three other ways the documents themselves may word what the question asks - their likely terms and synonyms, abbreviations (a country's code for its name) and full names of what is abbreviated, technical or trade names, the usual phrase for the relationship asked about (for "used alongside": "in combination with", "concomitant", "add-on") - each a short phrase. Empty when the question already uses the documents' own words.

aspects: the distinct parts a complete answer must cover, each as a short phrase in the question's terms - each thing, group, place, time, side of a comparison or quantity it asks about (for "How did X and Y differ in A and B?": X on A, X on B, Y on A, Y on B, or the comparison of each). One aspect when it asks one thing. Words on where the answer is to be found or how it is put together - across, together, collectively, overall, the studies, findings or research - are part of no aspect.

filter: only conditions the question sets on the documents themselves; leave each empty (null for years, "any" for role) when it sets none.
- organizations and role: an organization the documents must name, and the part it plays - author when they are by it (an agency that prepared them), commissioner when they were made for it, subject when they discuss it, source when they cite it, any otherwise.
- places: countries, regions or markets the documents must cover.
- from_year, to_year: the years the documents must date from, inclusive; both the same for one year.
- samples: groups the documents' work must have surveyed or interviewed, such as pharmacists or nurses.`;

/** Classify a question; a failure answers "other", which changes nothing downstream. */
export async function classifyQuestion(question: string, signal?: AbortSignal): Promise<QuestionScope> {
  const fallback: QuestionScope = { scope: "other", assumptions: [], counts: false, entities: [], aspects: [], phrasings: [], filter: EMPTY_FILTER };
  const model = resolveAskModel();
  if (!model || !question.trim()) {
    return fallback;
  }
  const timeout = AbortSignal.timeout(QUESTION_SCOPE_TIMEOUT_MS);
  try {
    const result = await generateText({
      model: model.languageModel,
      output: Output.object({ schema: SCOPE_OUTPUT }),
      ...model.structuredOptions,
      temperature: 0,
      maxOutputTokens: QUESTION_SCOPE_MAX_OUTPUT_TOKENS,
      abortSignal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      instructions: SYSTEM,
      prompt: question,
    });
    const output = result.output;
    if (!output) {
      return fallback;
    }
    const clean = (items: string[] | undefined) => (items ?? []).map((item) => item.trim()).filter(Boolean);
    const filter = output.filter ?? {};
    return {
      scope: output.scope,
      assumptions: clean(output.assumptions),
      counts: output.counts,
      entities: clean(output.entities),
      aspects: clean(output.aspects),
      phrasings: clean(output.phrasings),
      filter: {
        organizations: clean(filter.organizations),
        role: !filter.role || filter.role === "any" ? null : filter.role,
        places: clean(filter.places),
        fromYear: filter.from_year ?? null,
        toYear: filter.to_year ?? null,
        samples: clean(filter.samples),
      },
    };
  } catch (error) {
    console.error(`Ask: the question could not be classified: ${errorMessage(error)}`);
    return fallback;
  }
}

/** Whether an answer must account for document after document. */
export function spansDocuments(scope: QuestionScope): boolean {
  return scope.scope === "several_documents" || scope.scope === "collection";
}

/** What the agent is told about the question before it starts. */
export function scopeNote(scope: QuestionScope): string | null {
  const lines: string[] = [];
  if (scope.assumptions.length) {
    lines.push(
      "This question takes for granted:",
      ...scope.assumptions.map((item) => `- ${item}`),
      "These usually hold. Only when a document states the opposite of one, say so in your first sentence, naming the document. " +
        "Otherwise do not discuss them - neither that they hold nor that the documents do not mention them - and answer the question. " +
        "One about what the collection holds - that documents or studies on something exist - holds when any document bears on it.",
    );
  }
  if (spansDocuments(scope)) {
    lines.push("The answer must account for every document that bears on the question: read them one by one first.");
  }
  if (scope.counts) {
    lines.push(
      "The question counts things: list each one you count, and say whether you counted documents or folders. " +
        "To count documents by who prepared them, for whom, when, where or whom they sampled, use countDocuments.",
    );
  }
  return lines.length ? lines.join("\n") : null;
}

import { Output, streamText } from "ai";
import { z } from "zod";
import { errorMessage } from "./errors";
import { FairGate } from "./gate";
import { resolveReaderModel } from "./model";

/**
 * Read each document on its own, then answer from what every one of them says.
 *
 * A question across many documents - which of them found X, how they compare,
 * how many did Y - fails when one search gathers passages for all of them at
 * once: the documents that rank highest crowd out the rest, and the answer
 * summarises a few of them as if they were all. Here every candidate document
 * is read separately, with its own passages and catalogue card, by parallel
 * calls, and reports what it says on the question or that it says nothing.
 * The agent then writes one answer that has to account for each of them.
 */

/** The most documents one question reads separately. */
export const PER_DOCUMENT_MAX_DOCUMENTS = 64;
/**
 * Calls in flight at once. Each is short - a few thousand tokens in, a few
 * hundred out - so this is what decides how long a question across many
 * documents takes: enough to keep several engines busy, and still a share of
 * what a serving fleet admits at once.
 */
export const PER_DOCUMENT_CONCURRENCY = 16;
/**
 * Calls in flight across every question the console answers at once, unless
 * `FLAKEGRAPH_ASK_READ_SLOTS` says otherwise: below what the engines that serve
 * people run at once, so a call is sent when an engine can start it and its
 * timeout measures the read, not a queue.
 */
export const PER_DOCUMENT_SHARED_SLOTS = 40;
/** Passages each document is read from. */
export const PER_DOCUMENT_PASSAGES = 10;
/** How much of one document's passages and card a call reads. */
export const PER_DOCUMENT_CONTEXT_CHAR_LIMIT = 14_000;
export const PER_DOCUMENT_MAX_OUTPUT_TOKENS = 1_600;
// Measured from when the reading is sent: under load a reading waits at the
// engine, and a shorter limit cuts many readings short behind a busy gateway.
export const PER_DOCUMENT_CALL_TIMEOUT_MS = 240_000;
/** A document whose call fails is read once more before it is reported unread. */
export const PER_DOCUMENT_ATTEMPTS = 2;
const MAX_FACTS = 10;
const MAX_FACT_CHARACTERS = 400;
const MAX_QUOTE_CHARACTERS = 300;
const MAX_ANSWER_CHARACTERS = 900;
const MAX_ISSUES = 5;

export interface DocumentPassage {
  page: number;
  sectionPath: string[];
  text: string;
}

export interface PerDocumentSource {
  documentId: string;
  documentName: string;
  /** The document's catalogue card, when the graph has one. */
  card: string | null;
  /** The folder the document sits in: documents of one folder are usually one study, project or case. */
  group: string | null;
  /** The document's card record on one line - date, who prepared it and for whom, places, sample - when it has one. */
  record?: string | null;
  passages: DocumentPassage[];
}

/** An assumption of the question that a document contradicts or leaves unsupported where it should state it. */
export interface PremiseIssue {
  assumption: string;
  verdict: "contradicted" | "unsupported";
  why: string;
}

export interface DocumentFinding {
  documentId: string;
  documentName: string;
  group?: string | null;
  /** The document's card record on one line, when it has one. */
  record?: string;
  relevant: boolean;
  answer: string;
  /** Each fact with the exact words of the document it rests on. */
  facts: { statement: string; quote: string; page: number | null }[];
  premiseIssues?: PremiseIssue[];
  /** Why the document could not be read, when it could not. */
  failure?: string;
}

const FindingSchema = z.object({
  relevant: z.boolean(),
  answer: z.string().max(MAX_ANSWER_CHARACTERS),
  facts: z
    .array(
      z.object({
        statement: z.string().max(MAX_FACT_CHARACTERS),
        quote: z.string().max(MAX_QUOTE_CHARACTERS),
        page: z.number().int().nullable(),
      }),
    )
    .max(MAX_FACTS),
  premise_issues: z
    .array(
      z.object({
        assumption: z.string().max(MAX_FACT_CHARACTERS),
        verdict: z.enum(["contradicted", "unsupported"]),
        why: z.string().max(MAX_FACT_CHARACTERS),
      }),
    )
    .max(MAX_ISSUES),
});

const SYSTEM = `You read one document for one question and report only what that document states that bears on it.

- relevant is true when the document says anything that answers or bears on the question, false when it says nothing about it. A document that only shares the question's subject - the same product, disease or market - without stating anything the question asks for is not relevant.
- answer is what this document says on the question, in one to three sentences, keeping its numbers, units, dates, places, sample sizes and qualifiers exactly as written. Report only what it states: never what it does not mention, state or cover - a gap is not a finding, and when nothing is left the document is not relevant. A statement the document itself makes - that a sample excluded a group, that a market was not surveyed - is a finding. Leave answer empty when relevant is false.
- facts are the specific statements behind the answer - each with quote, the exact words of the passage or card it rests on (copied, not paraphrased), and the page it is on (null when not given). Prefer facts with numbers, and give every number the document states on the question.
- premise_issues: the question may take things for granted (listed as assumptions). For each assumption about what this document itself reports - its own study, sample, places, dates or results - say if the document contradicts it, or does not support it where it is the document that should state it, and why in one sentence. Leave it empty when the document agrees or does not concern the assumption. Leave out assumptions about other documents or the collection - that studies on a subject exist, how many there are, what a set of them covers: one document can neither contradict nor fail to support those, and being a single study, or not mentioning something, is no contradiction.
- Use only the card and passages given. Never use outside knowledge, and never infer what the document does not say.`;

/**
 * A sentence that reports what the document leaves out - "The document does not
 * state ..." - rather than something it says. A reader asked to report only
 * what a document states still writes these; they read as findings and lead the
 * answer to deny what other documents show. A statement the document makes
 * about its own scope ("the study did not include beekeepers") is kept.
 */
const GAP_VERBS =
  "(?:explicitly |specifically |directly )?(?:state|say|mention|specify|report|cover|provide|discuss|address|describe|indicate|identify|give|detail|contain|present|list|explain|name|quantify|clarify|reference|break down|offer)\\b";
const GAP_SENTENCE = new RegExp(
  `^(?:(?:the|this) (?:document|report|presentation|deck|text|source|card|passage)s?|it) (?:also )?(?:does not|doesn't|do not|did not|never) ${GAP_VERBS}`,
  "i",
);
const NO_INFORMATION_SENTENCE =
  /^(?:there (?:is|are) )?no (?:information|data|details|mention|figures|numbers) (?:is |are )?(?:given|provided|reported|stated|available|on|about|of|for)\b/i;

/** The answer without the sentences that only report what the document leaves out. */
export function withoutGaps(answer: string): string {
  return answer
    .trim()
    .split(/(?<=[.!?])\s+(?=[A-Z"'(])/)
    .filter((sentence) => {
      const text = sentence.trim();
      // "It does not state X, but reports Y" still carries a finding.
      const gap = GAP_SENTENCE.test(text) || NO_INFORMATION_SENTENCE.test(text);
      return !gap || /\b(?:but|however|instead|although|while)\b/i.test(text);
    })
    .join(" ")
    .trim();
}

/** Render one document's card and passages within the context bound. */
export function documentContext(source: PerDocumentSource, limit = PER_DOCUMENT_CONTEXT_CHAR_LIMIT): string {
  const parts: string[] = [`Document: ${source.documentName}`];
  if (source.card) {
    parts.push(`Card:\n${source.card}`);
  }
  let used = parts.join("\n\n").length;
  for (const passage of source.passages) {
    const heading = passage.sectionPath.length ? ` ${passage.sectionPath.join(" > ")}` : "";
    const block = `[p${passage.page}]${heading}\n${passage.text}`;
    if (used + block.length + 2 > limit) {
      const room = limit - used - 2;
      if (room > 200) {
        parts.push(`${block.slice(0, room)} …`);
      }
      break;
    }
    parts.push(block);
    used += block.length + 2;
  }
  return parts.join("\n\n");
}

/**
 * Read every source for the question, in parallel, and return their findings
 * in the order given. A document whose call fails is reported as unread
 * rather than left out, so the answer can say it could not check it.
 */
export async function readEachDocument(
  question: string,
  sources: PerDocumentSource[],
  options: {
    concurrency?: number;
    signal?: AbortSignal;
    onProgress?: (done: number, total: number) => void;
    /** What the question takes for granted, checked against each document. */
    assumptions?: readonly string[];
  } = {},
): Promise<DocumentFinding[]> {
  const model = resolveReaderModel();
  if (!model) {
    throw new Error("Reading documents one by one needs the console's model.");
  }
  const results: DocumentFinding[] = new Array(sources.length);
  const gate = sharedGate();
  const tenant = Symbol(question);
  let next = 0;
  let done = 0;
  const worker = async () => {
    while (next < sources.length) {
      const index = next++;
      const source = sources[index]!;
      let finding: DocumentFinding;
      let attempts = 0;
      do {
        const release = await gate.acquire(tenant, options.signal);
        try {
          finding = await readOne(question, source, model, options.signal, options.assumptions ?? []);
        } finally {
          release();
        }
        options.signal?.throwIfAborted();
        attempts += 1;
      } while (finding.failure && attempts < PER_DOCUMENT_ATTEMPTS);
      results[index] = finding;
      done += 1;
      options.onProgress?.(done, sources.length);
    }
  };
  const width = Math.max(1, Math.min(options.concurrency ?? PER_DOCUMENT_CONCURRENCY, sources.length));
  await Promise.all(Array.from({ length: width }, worker));
  return results;
}

let gate: FairGate | null = null;

/** The one gate every question's reads share. */
function sharedGate(): FairGate {
  if (!gate) {
    const configured = Number.parseInt(process.env.FLAKEGRAPH_ASK_READ_SLOTS ?? "", 10);
    gate = new FairGate(Number.isFinite(configured) && configured > 0 ? configured : PER_DOCUMENT_SHARED_SLOTS);
  }
  return gate;
}

async function readOne(
  question: string,
  source: PerDocumentSource,
  model: NonNullable<ReturnType<typeof resolveReaderModel>>,
  signal: AbortSignal | undefined,
  assumptions: readonly string[],
): Promise<DocumentFinding> {
  const base = {
    documentId: source.documentId,
    documentName: source.documentName,
    group: source.group,
    ...(source.record ? { record: source.record } : {}),
  };
  if (!source.card && source.passages.length === 0) {
    return { ...base, relevant: false, answer: "", facts: [] };
  }
  const timeout = AbortSignal.timeout(PER_DOCUMENT_CALL_TIMEOUT_MS);
  // Streamed although the reading is used whole: a model that thinks before
  // it writes sends nothing meanwhile, and fetch gives up on a response that
  // is silent for 300 seconds. A failed stream keeps its own error as reason.
  let failed: unknown;
  try {
    const result = streamText({
      model: model.languageModel,
      output: Output.object({ schema: FindingSchema }),
      ...model.structuredOptions,
      temperature: 0,
      maxOutputTokens: PER_DOCUMENT_MAX_OUTPUT_TOKENS,
      abortSignal: signal ? AbortSignal.any([signal, timeout]) : timeout,
      instructions: SYSTEM,
      prompt: [
        `Question: ${question}`,
        assumptions.length ? `Assumptions of the question:\n${assumptions.map((item) => `- ${item}`).join("\n")}` : "",
        documentContext(source),
      ]
        .filter(Boolean)
        .join("\n\n"),
      onError: ({ error }) => {
        failed ??= error;
      },
    });
    const output = await Promise.resolve(result.output).catch((error: unknown) => {
      throw failed ?? error;
    });
    if (!output) {
      return { ...base, relevant: false, answer: "", facts: [], failure: "the model returned nothing" };
    }
    // Nothing left once the gaps are gone means the document says nothing on it.
    const answer = output.relevant ? withoutGaps(output.answer) : "";
    const relevant = output.relevant && answer.length > 0;
    return {
      ...base,
      relevant,
      answer,
      facts: relevant ? output.facts.filter((fact) => fact.statement.trim()) : [],
      premiseIssues: output.premise_issues.filter((issue) => issue.assumption.trim()),
    };
  } catch (error) {
    return { ...base, relevant: false, answer: "", facts: [], failure: errorMessage(error) };
  }
}

/**
 * Findings as the agent reads them.
 *
 * Problems with the question's assumptions come first, because an answer must
 * open with them. Relevant documents follow, grouped by the folder they sit in
 * when several share one - such documents are usually one study, project or
 * case, and a count of those is a count of folders, not files - and each fact
 * carries the document's own words, so numbers are not carried from memory.
 */
export function renderFindings(findings: DocumentFinding[]): string {
  const relevant = findings.filter((finding) => finding.relevant);
  const unread = findings.filter((finding) => finding.failure);
  const silent = findings.filter((finding) => !finding.relevant && !finding.failure);
  const groups = new Map<string, DocumentFinding[]>();
  for (const finding of relevant) {
    const key = finding.group?.trim() || finding.documentName;
    groups.set(key, [...(groups.get(key) ?? []), finding]);
  }
  const grouped = [...groups.values()].some((members) => members.length > 1);
  const lines: string[] = [
    `Read ${findings.length} documents one by one: ${relevant.length} bear on the question` +
      (grouped ? `, in ${groups.size} folders` : "") +
      `, ${silent.length} do not${unread.length ? `, ${unread.length} could not be read` : ""}. ` +
      "Every document that bears on it is listed below. Each one's findings are added after your answer, study by study, " +
      "so write what they show together - patterns, comparisons, counts, differences, with their numbers - naming the studies behind each point, " +
      "rather than going through them one by one. Open with what they show. Never say that a document listed below does not bear on the question, " +
      "or that the collection lacks what one of them states. A count is a count of the folders or documents listed below, each one named.",
  ];
  // Documents that bear on the question settle its assumptions. One that says
  // nothing on it speaks only to an assumption about itself, and while others
  // bear on it, its "contradicted" usually takes one study for the collection.
  const issues = (relevant.length ? relevant : findings).flatMap((finding) =>
    (finding.premiseIssues ?? []).map((issue) => ({ ...issue, documentName: finding.documentName })),
  );
  if (issues.length) {
    lines.push(
      "",
      "## Problems with the question's assumptions - open the answer with these. Each is what one document states about itself; " +
        "an assumption about the collection as a whole holds when any document listed below supports it",
    );
    for (const issue of issues) {
      lines.push(`- ${issue.verdict}: "${issue.assumption}" - ${issue.why} (${issue.documentName})`);
    }
  }
  for (const [group, members] of groups) {
    if (grouped) {
      lines.push("", `## Folder: ${group} (${members.length} document${members.length === 1 ? "" : "s"})`);
    }
    for (const finding of members) {
      lines.push("", `${grouped ? "###" : "##"} ${finding.documentName} (${finding.documentId})`);
      if (finding.record) {
        lines.push(`Record: ${finding.record}`);
      }
      lines.push(finding.answer);
      for (const fact of finding.facts) {
        const page = fact.page != null ? `[p${fact.page}] ` : "";
        const quote = fact.quote.trim() ? ` - "${fact.quote.trim()}"` : "";
        lines.push(`- ${page}${fact.statement}${quote}`);
      }
    }
  }
  if (silent.length) {
    lines.push("", `Say nothing on it: ${silent.map((finding) => finding.documentName).join("; ")}`);
  }
  if (unread.length) {
    lines.push("", `Could not be read: ${unread.map((finding) => finding.documentName).join("; ")}`);
  }
  return lines.join("\n");
}

/** One document's finding as the answer shows it after its synthesis. */
export interface StudyFinding {
  documentId: string;
  documentName: string;
  group: string | null;
  answer: string;
  /** Pages its facts rest on. */
  pages: number[];
}

/** The findings that bear on the question, as the answer lists them study by study. */
export function studyFindings(findings: DocumentFinding[]): StudyFinding[] {
  return findings
    .filter((finding) => finding.relevant && finding.answer.trim())
    .map((finding) => ({
      documentId: finding.documentId,
      documentName: finding.documentName,
      group: finding.group?.trim() || null,
      answer: finding.answer.trim(),
      pages: [...new Set(finding.facts.map((fact) => fact.page).filter((page): page is number => page != null))].sort(
        (left, right) => left - right,
      ),
    }));
}

/** The study findings a tool output carries, read defensively since it arrives as plain data. */
export function studyFindingsFromOutput(output: unknown): StudyFinding[] {
  const studies = output && typeof output === "object" ? (output as { studies?: unknown }).studies : undefined;
  if (!Array.isArray(studies)) {
    return [];
  }
  return studies.filter(
    (study): study is StudyFinding =>
      Boolean(study) &&
      typeof study.documentId === "string" &&
      typeof study.documentName === "string" &&
      typeof study.answer === "string" &&
      Array.isArray(study.pages),
  );
}

/**
 * Every document that bears on the question with what it says, grouped by the
 * folder it sits in, so an answer accounts for each of them however it is
 * written: a synthesis across many documents names the ones behind each point,
 * and this lists all of them.
 */
export function renderStudies(studies: readonly StudyFinding[]): string {
  if (!studies.length) {
    return "";
  }
  const groups = new Map<string, StudyFinding[]>();
  for (const study of studies) {
    const key = study.group ?? study.documentName;
    groups.set(key, [...(groups.get(key) ?? []), study]);
  }
  const lines = ["## Study by study"];
  for (const [group, members] of groups) {
    lines.push("", `### ${group}`);
    for (const study of members) {
      const pages = study.pages.length ? ` (p. ${study.pages.join(", ")})` : "";
      lines.push(study.group ? `- **${study.documentName}**${pages}: ${study.answer}` : `${study.answer}${pages}`);
    }
  }
  return lines.join("\n");
}

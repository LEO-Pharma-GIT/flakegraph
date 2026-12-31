import { simulateStreamingMiddleware, wrapLanguageModel } from "ai";
import { MockLanguageModelV4 } from "ai/test";
import { describe, expect, it, vi } from "vitest";
import type { AskModel } from "./model";

const prompts: string[] = [];
const formats: unknown[] = [];
let inFlight = 0;
let mostInFlight = 0;
const flaky = new Set<string>();
/** What the call choosing the documents the answer rests on replies; null when it fails. */
let many: Array<Record<string, unknown>> | null = null;
let chosen: number[] | null = [];

const reply = (text: string, finish: "stop" | "length" = "stop") => ({
  content: [{ type: "text" as const, text }],
  finishReason: { unified: finish, raw: undefined },
  usage: {
    inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined },
    outputTokens: { total: 1, text: 1, reasoning: undefined },
  },
  warnings: [],
});

/** Readings that a strict check of the schema, or the reader's verdict alone, would lose. */
function awkwardReading(prompt: string) {
  const fact = (statement: string, quote: string) => ({ statement, quote, page: 4, aspect: 1, kind: "result" });
  if (prompt.includes("Long report")) {
    // Over every bound: a long answer, a long quote, a page as text and a kind the schema does not know.
    return reply(
      JSON.stringify({
        facts: [{ statement: "Uptake rose in the north.", quote: `Uptake rose in the north. ${"More detail follows here. ".repeat(30)}`, page: "p4", aspect: 1, kind: "finding" }],
        answer: `Uptake rose in the north. ${"Every region reported a rise in uptake over the period. ".repeat(20)}`,
        premise_issues: [],
        relevant: true,
      }),
    );
  }
  if (prompt.includes("Doubtful report")) {
    // The verdict says silent, but a fact on the question was found; a gap is no fact.
    return reply(
      JSON.stringify({
        facts: [fact("The report was prepared by Northwind Research.", "Prepared by: Northwind Research"), fact("The document does not state a sample size.", "")],
        answer: "",
        premise_issues: [],
        relevant: false,
      }),
    );
  }
  if (prompt.includes("Foreign report")) {
    // A reading of something else altogether: its numbers happen to be the document's, its words are not.
    return reply(
      JSON.stringify({
        facts: [fact("The caller was asked to ring back on 12/12/2025.", "12/12/2025 - caller asked to ring back")],
        answer: "The caller was asked to ring back on 12/12/2025.",
        premise_issues: [],
        relevant: true,
      }),
    );
  }
  if (many && prompt.includes("Plot report") && prompt.includes("Plot 1 gave") && !prompt.includes("One document was read in parts")) {
    return reply(JSON.stringify({ facts: many, answer: "", premise_issues: [], relevant: true }));
  }
  if (prompt.includes("Mixed report")) {
    // One quote with a typo mended and a line joined, one that is not the document's.
    return reply(
      JSON.stringify({
        facts: [
          fact("Uptake rose in the north.", "Uptake rose in the north, survey 2025"),
          fact("The caller was asked to ring back.", "caller asked to ring back"),
        ],
        answer: "Uptake rose in the north.",
        premise_issues: [],
        relevant: true,
      }),
    );
  }
  if (prompt.includes("Terse report")) {
    // A stray label where the summary should be.
    return reply(
      JSON.stringify({ facts: [fact("Uptake rose in the north.", "Uptake rose in the north."), fact("It fell in the south.", "It fell in the south.")], answer: "## Facts", premise_issues: [], relevant: true }),
    );
  }
  if (prompt.includes("Slipping report")) {
    // One sentence and one fact slip into another language; the name in it is the document's.
    return reply(
      JSON.stringify({
        facts: [fact("Uptake of 北方 seed rose.", "Uptake of 北方 seed rose."), fact("It fell in the 南方.", "It fell in the south.")],
        answer: "Uptake of 北方 seed rose. It fell in the 南方.",
        premise_issues: [],
        relevant: true,
      }),
    );
  }
  if (prompt.includes("Topic report")) {
    // Silent by its verdict, with only a description of what the document is about.
    return reply(JSON.stringify({ facts: [], answer: "The report is about soil.", premise_issues: [], relevant: false }));
  }
  if (prompt.includes("Cut report")) {
    // Stopped at the output limit in the middle of its second fact.
    const whole = JSON.stringify({
      facts: [fact("Uptake rose in the north.", "Uptake rose in the north."), fact("Uptake fell in the south.", "Uptake fell in the south.")],
      answer: "Uptake rose in the north.",
      premise_issues: [],
      relevant: true,
    });
    return reply(whole.slice(0, whole.indexOf("fell in the south") + 4), "length");
  }
  return null;
}

function scriptedModel(): AskModel {
  const languageModel = new MockLanguageModelV4({
    doGenerate: async (options) => {
      const prompt = JSON.stringify(options.prompt);
      prompts.push(prompt);
      formats.push(options.responseFormat);
      const awkward = awkwardReading(prompt);
      if (awkward) {
        return awkward;
      }
      if (prompt.includes("Documents were read one by one")) {
        if (chosen === null) throw new Error("engine unavailable");
        return reply(JSON.stringify({ parts: [{ part: 1, documents: chosen }] }));
      }
      if (prompt.includes("One document was read in parts")) {
        // The last fact listed is the one that answers.
        return reply(JSON.stringify({ facts: [Math.max(...[...prompt.matchAll(/\\n\[(\d+)\]/g)].map((found) => Number(found[1])))] }));
      }
      if (prompt.includes("Broken report")) {
        throw new Error("engine unavailable");
      }
      const name = /Document: (Flaky [^\\]+?)\\n/.exec(prompt)?.[1];
      if (name && !flaky.has(name)) {
        flaky.add(name);
        throw new Error("timed out");
      }
      if (prompt.includes("Slow")) {
        inFlight += 1;
        mostInFlight = Math.max(mostInFlight, inFlight);
        await new Promise((resolve) => setTimeout(resolve, 20));
        inFlight -= 1;
      }
      const relevant = prompt.includes("With irrigation");
      const text = JSON.stringify({
        relevant,
        answer: relevant ? "Irrigated plots yielded 12% more. Rain-fed plots yielded 37% less." : "",
        facts: relevant
          ? [
              { statement: "Yield rose 12% with irrigation.", quote: "With irrigation the yield rose 12%.", page: 3, aspect: 0, kind: "result" },
              { statement: "Yield fell 37% without it.", quote: "Yield fell without it.", page: 3, aspect: 0, kind: "result" },
            ]
          : [],
        premise_issues: prompt.includes("Soil survey")
          ? [{ assumption: "The soil survey covered irrigation", verdict: "contradicted", why: "It measured pH only." }]
          : [],
      });
      return {
        content: [{ type: "text", text }],
        finishReason: { unified: "stop", raw: undefined },
        usage: {
          inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined },
          outputTokens: { total: 1, text: 1, reasoning: undefined },
        },
        warnings: [],
      };
    },
  });
  return {
    // The reader streams its calls - a model that thinks for minutes before it
    // writes would otherwise send nothing, and fetch gives up on a silent
    // response - and each is answered whole, as scripted.
    languageModel: wrapLanguageModel({
      model: languageModel,
      middleware: [
        {
          specificationVersion: "v4",
          wrapGenerate: async () => {
            throw new Error("a reading is streamed");
          },
        },
        simulateStreamingMiddleware(),
      ],
    }),
    provider: "openai",
    modelId: "llm-interactive",
    billed: false,
    structuredOptions: { providerOptions: { openai: { reasoningEffort: "none" } } },
  };
}

vi.mock("./model", async (importOriginal) => {
  const original = await importOriginal<typeof import("./model")>();
  return { ...original, resolveAskModel: () => scriptedModel(), resolveReaderModel: () => scriptedModel() };
});

process.env.FLAKEGRAPH_ASK_READ_SLOTS = "3";
const { PER_DOCUMENT_ATTEMPTS, documentContext, fairShares, firstFacts, mergeFindings, passagesShown, quoteStated, readEachDocument, renderFindings, renderStudies, sectionSources, statedWords, studyFindings, studyFindingsFromOutput, withoutGaps, withoutGuessedForms } =
  await import("./per-document");

const source = (id: string, name: string, text: string, group: string | null = null) => ({
  documentId: id,
  documentName: name,
  card: null,
  group,
  passages: [{ page: 3, sectionPath: ["Results"], text }],
});

describe("readEachDocument", () => {
  it("reads every document separately, with the question's assumptions, in the order given", async () => {
    prompts.length = 0;
    const findings = await readEachDocument(
      "What did irrigation change?",
      [
        source("doc_a", "Orchard trial", "With irrigation the yield rose 12%.", "farms/trial"),
        source("doc_b", "Soil survey", "Soil pH ranged from 5.5 to 7."),
        source("doc_c", "Broken report", "Unreadable."),
        { documentId: "doc_d", documentName: "Empty file", card: null, group: null, passages: [] },
      ],
      { assumptions: ["The soil survey covered irrigation"] },
    );

    expect(findings.map((finding) => [finding.documentId, finding.relevant])).toEqual([
      ["doc_a", true],
      ["doc_b", false],
      ["doc_c", false],
      ["doc_d", false],
    ]);
    expect(findings[0]?.facts[0]?.quote).toBe("With irrigation the yield rose 12%.");
    expect(findings[0]?.group).toBe("farms/trial");
    expect(findings[1]?.premiseIssues?.[0]?.verdict).toBe("contradicted");
    expect(findings[2]?.failure).toContain("engine unavailable");
    // A document with nothing to read costs no call, one that fails is read once more; every call sees the assumptions.
    expect(prompts).toHaveLength(2 + PER_DOCUMENT_ATTEMPTS);
    expect(prompts.filter((prompt) => prompt.includes("Broken report"))).toHaveLength(PER_DOCUMENT_ATTEMPTS);
    expect(prompts.every((prompt) => prompt.includes("The soil survey covered irrigation"))).toBe(true);
  });
});

describe("readEachDocument with further sections", () => {
  it("finds and reads a document's further sections only once its first reading bears on the question", async () => {
    const more = { doc_s: 0, doc_t: 0 };
    const further = (id: "doc_s" | "doc_t") => async () => {
      more[id] += 1;
      return [[{ page: 40, sectionPath: ["Annex"], text: "With irrigation the yield rose 12% on the slopes too." }]];
    };
    const before = prompts.length;
    const [bearing, silent] = await readEachDocument("What did irrigation change?", [
      { ...source("doc_s", "Season report", "With irrigation the yield rose 12%."), moreSections: further("doc_s") },
      { ...source("doc_t", "Soil notes", "Soil pH ranged from 5.5 to 7."), moreSections: further("doc_t") },
    ]);

    expect(more).toEqual({ doc_s: 1, doc_t: 0 });
    expect(bearing?.sections).toEqual({ read: 2, failed: 0 });
    expect(silent?.relevant).toBe(false);
    expect(prompts.length - before).toBe(3);
  });

  it("chooses among many that bear on the question the ones the answer rests on, and reads those further", async () => {
    const read: string[] = [];
    const sources = ["north", "south", "east", "west"].map((name) => ({
      ...source(`doc_${name}`, `Report ${name}`, "With irrigation the yield rose 12%."),
      moreSections: async () => {
        read.push(name);
        return [[{ page: 9, sectionPath: ["Later"], text: "With irrigation the soil held." }]];
      },
    }));
    chosen = [2, 4, 9];
    const findings = await readEachDocument("What did irrigation change?", sources);
    expect(read).toEqual(["south", "west"]);
    expect(findings.map((finding) => finding.side ?? false)).toEqual([true, false, true, false]);

    // Without a choice every document counts the same and none is read further.
    read.length = 0;
    chosen = null;
    const unchosen = await readEachDocument("What did irrigation change?", sources);
    expect(read).toEqual([]);
    expect(unchosen.some((finding) => finding.side)).toBe(false);
  });
});

describe("a document the question rests on", () => {
  const recorder = (name: string, asked: Record<string, boolean>, sections = 1) => ({
    ...source(`doc_${name}`, `Report ${name}`, "With irrigation the yield rose 12%."),
    moreSections: async (whole: boolean) => {
      asked[name] = whole;
      return Array.from({ length: sections }, (_, at) => [{ page: 9 + at, sectionPath: ["Later"], text: "With irrigation the yield rose 12%." }]);
    },
  });

  it("is read whole when there are few of them, or when the question points at it", async () => {
    const few: Record<string, boolean> = {};
    await readEachDocument("What did irrigation change?", [recorder("north", few), recorder("south", few)]);
    expect(few).toEqual({ north: true, south: true });

    const many: Record<string, boolean> = {};
    chosen = [1, 2, 3, 4];
    await readEachDocument("What did irrigation change?", ["north", "south", "east", "west"].map((name) => recorder(name, many)), {
      named: new Set(["doc_east"]),
    });
    chosen = null;
    expect(many).toEqual({ north: false, south: false, east: true, west: false });
  });

  it("is read in more parts than one read by its best passages alone", async () => {
    const [finding] = await readEachDocument("What did irrigation change?", [recorder("north", {}, 20)]);
    expect(finding?.sections).toEqual({ read: 12, failed: 0 });
  });

  it("puts the facts that answer the question first, and sums itself up by them", async () => {
    const facts = Array.from({ length: 8 }, (_, at) => ({ statement: `Plot ${at + 1} gave ${at + 20} sacks.`, quote: `Plot ${at + 1} gave ${at + 20} sacks.`, page: 4, aspect: 0, kind: "result" }));
    many = facts;
    const [finding] = await readEachDocument("What did irrigation change?", [
      {
        ...source("doc_plots", "Plot report", facts.map((fact) => fact.quote).join(" ")),
        moreSections: async () => [[{ page: 5, sectionPath: [], text: "With irrigation the yield rose 12%." }]],
      },
    ]);
    many = null;
    const answering = "Yield rose 12% with irrigation.";
    expect(finding?.facts.length).toBeGreaterThan(6);
    expect(finding?.answer.startsWith(finding!.facts[0]!.statement)).toBe(true);
    expect(finding?.answer).not.toContain("Plot 1 gave");
    expect(finding?.facts.map((fact) => fact.statement)).toContain(answering);
  });
});

describe("readEachDocument under load", () => {
  it("reads a document again when its call fails once", async () => {
    const [finding] = await readEachDocument("What did irrigation change?", [
      source("doc_f", "Flaky report", "With irrigation the yield rose 12%."),
    ]);
    expect(finding?.failure).toBeUndefined();
    expect(finding?.relevant).toBe(true);
  });

  it("reads a document as soon as its passages are found, without waiting for the others'", async () => {
    let gathered!: (value: ReturnType<typeof source>) => void;
    const late = new Promise<ReturnType<typeof source>>((resolve) => (gathered = resolve));
    const before = prompts.length;
    const reading = readEachDocument("What did irrigation change?", [
      late,
      Promise.resolve(source("doc_ready", "Ready report", "With irrigation the yield rose 12%.")),
    ]);
    await vi.waitFor(() => expect(prompts.slice(before).some((prompt) => prompt.includes("Ready report"))).toBe(true));
    gathered(source("doc_late", "Late report", "Soil pH ranged from 5.5 to 7."));
    expect((await reading).map((finding) => finding.documentId)).toEqual(["doc_late", "doc_ready"]);
  });

  it("keeps the calls of every question together within the shared slots", async () => {
    mostInFlight = 0;
    const slow = (prefix: string) =>
      Array.from({ length: 5 }, (_, index) => source(`${prefix}_${index}`, `Slow ${prefix} ${index}`, "Soil pH ranged from 5.5 to 7."));
    const [first, second] = await Promise.all([
      readEachDocument("What did irrigation change?", slow("a")),
      readEachDocument("What did irrigation change?", slow("b")),
    ]);
    expect(first).toHaveLength(5);
    expect(second).toHaveLength(5);
    expect(mostInFlight).toBe(3);
  });
});

describe("withoutGaps", () => {
  it("leaves no opening words behind when the rest of the sentence only reports a gap", () => {
    expect(withoutGaps("Uptake rose. However, the document does not state a price.")).toBe("Uptake rose.");
    expect(withoutGaps("For the north, the document does not report uptake.")).toBe("");
    expect(withoutGaps("Yield rose 12%, but the document does not state a price.")).toBe("Yield rose 12%.");
  });

  it("drops sentences that report what the document leaves out and keeps what it states", () => {
    expect(
      withoutGaps("The document does not state last year's yields. It reports that the north field was the wettest. It does not mention pricing."),
    ).toBe("It reports that the north field was the wettest.");
    expect(withoutGaps("There is no information on Japan. The report does not specify a sample size.")).toBe("");
  });

  it("drops what one document cannot settle about the others, and a closing clause saying so", () => {
    expect(withoutGaps("It does not compare Brand A directly with Brand B.")).toBe("");
    expect(
      withoutGaps("Germination is 12% higher overall. The document does not compare its findings with other studies, so consistency cannot be assessed from it."),
    ).toBe("Germination is 12% higher overall.");
    expect(withoutGaps("It covers only growers on the plain, so it cannot say how planting differed across regions.")).toBe(
      "It covers only growers on the plain.",
    );
  });

  it("drops what a document holds none of, however it is put", () => {
    expect(withoutGaps("The document reports no head-to-head comparison of Brand A with Brand B.")).toBe("");
    expect(withoutGaps("This slide deck does not compare Brand A with Brand B.")).toBe("");
    expect(withoutGaps("No direct Brand A comparison with Brand B is stated.")).toBe("");
    expect(withoutGaps("This report does not study the role of Brand A before Brand B.")).toBe("");
    expect(withoutGaps("The document reports no findings specifically on Brand A in children.")).toBe("");
    expect(withoutGaps("No collective comparison across studies is made in this document.")).toBe("");
    expect(withoutGaps("This report does not study Brand C; it surveys two co-operatives on Brand A.")).toBe("It surveys two co-operatives on Brand A.");
    expect(withoutGaps("Brand B leads sowing in the north; the document does not compare Brand A with Brand C.")).toBe(
      "Brand B leads sowing in the north.",
    );
    const finding = "The study reports no serious adverse events. No difference between arms was found.";
    expect(withoutGaps(finding)).toBe(finding);
  });

  it("keeps the document's statements about its own scope and gaps that carry a finding", () => {
    const scope = "No, the study did not include beekeepers; it surveyed nine growers.";
    expect(withoutGaps(scope)).toBe(scope);
    const withFinding = "The document does not state a total, but lists 3 waves.";
    expect(withoutGaps(withFinding)).toBe(withFinding);
  });
});

describe("renderFindings", () => {
  const finding = (id: string, name: string, group: string | null) => ({
    documentId: id,
    documentName: name,
    group,
    relevant: true,
    answer: `${name} says yes.`,
    facts: [{ statement: "A fact.", quote: "the exact words", page: 2 }],
  });

  it("ends with what to write from them when the answer combines several documents", () => {
    const findings = [finding("doc_a", "Orchard trial", null), finding("doc_b", "Soil survey", null)];
    expect(renderFindings(findings, undefined, { combines: true }).split("\n").at(-1)).toContain("Write a full answer");
    expect(renderFindings(findings)).not.toContain("Write a full answer");
    expect(renderFindings(findings.slice(0, 1), undefined, { combines: true })).not.toContain("Write a full answer");
  });

  it("opens with problems in the question's assumptions and lists each document with its quotes", () => {
    const text = renderFindings([
      finding("doc_a", "Orchard trial", null),
      {
        documentId: "doc_b",
        documentName: "Soil survey",
        relevant: false,
        answer: "",
        facts: [],
        premiseIssues: [{ assumption: "It covered irrigation", verdict: "contradicted" as const, why: "pH only." }],
      },
      { documentId: "doc_c", documentName: "Broken report", relevant: false, answer: "", facts: [], failure: "timeout" },
    ]);

    expect(text.split("\n")[0]).toContain("Read 3 documents one by one: 1 bear on the question, 1 do not, 1 could not be read.");
    expect(text.split("\n")[0]).toContain("Each one's findings are added after your answer, study by study");
    expect(text).toContain("Open with what they show.");
    expect(text).toContain("## Orchard trial (doc_a)\n- [p2] A fact. - \"the exact words\"");
    // A document that says nothing on the question does not settle its assumptions while others bear on it.
    expect(text).not.toContain("Problems with");
    expect(text).toContain("Say nothing on it: Soil survey");
    expect(text).toContain("Could not be read: Broken report");
  });

  it("shows contradictions only when no document bears on the question", () => {
    const issue = { assumption: "It covered irrigation", verdict: "contradicted" as const, why: "pH only." };
    const bearing = renderFindings([{ ...finding("doc_a", "Orchard trial", null), premiseIssues: [issue] }]);
    expect(bearing).not.toContain("Problems with the question's assumptions");
    expect(bearing).not.toContain("It covered irrigation");

    const silent = renderFindings([
      { documentId: "doc_b", documentName: "Soil survey", relevant: false, answer: "", facts: [], premiseIssues: [issue] },
    ]);
    expect(silent).toContain("Problems with the question's assumptions");
    expect(silent).toContain("- contradicted: \"It covered irrigation\" - pH only. (Soil survey)");
  });

  it("groups documents that share a folder and counts the folders", () => {
    const text = renderFindings([
      finding("doc_a", "Wave 1 report", "study-17"),
      finding("doc_b", "Wave 1 appendix", "study-17"),
      finding("doc_c", "Pilot", "study-20"),
    ]);

    expect(text).toContain("3 bear on the question, in 2 folders");
    expect(text).toContain("## Folder: study-17 (2 documents)\n\n### Wave 1 report (doc_a)");
    expect(text).toContain("## Folder: study-20 (1 document)");
  });
});

describe("studyFindings and renderStudies", () => {
  it("lists each document that bears on the question under its folder, with the pages its facts rest on", () => {
    const studies = studyFindings([
      {
        documentId: "doc_a",
        documentName: "Wave 1 report",
        group: "study-17",
        relevant: true,
        answer: "Yield rose 12%.",
        facts: [
          { statement: "A.", quote: "a", page: 7 },
          { statement: "B.", quote: "b", page: 3 },
          { statement: "C.", quote: "c", page: 7 },
        ],
      },
      { documentId: "doc_b", documentName: "Soil survey", relevant: false, answer: "", facts: [] },
      { documentId: "doc_c", documentName: "Pilot", group: null, relevant: true, answer: "No change.", facts: [] },
    ]);
    expect(studies.map((study) => study.documentId)).toEqual(["doc_a", "doc_c"]);
    expect(renderStudies(studies)).toBe(
      "## Study by study\n\n### study-17\n- **Wave 1 report** (p. 3, 7): Yield rose 12%.\n\n### Pilot\nNo change.",
    );
    expect(renderStudies([])).toBe("");
  });

  it("names the documents that have nothing to add after those that do", () => {
    const study = (documentName: string, answer: string) => ({ documentId: documentName, documentName, group: null, answer, pages: [2] });
    expect(renderStudies([study("Survey", "Yield rose 12%."), study("Plan", ""), study("Memo", "")])).toBe(
      "## Study by study\n\n### Survey\nYield rose 12%. (p. 2)\n\nAlso read, with nothing to add: Plan; Memo.",
    );
    expect(renderStudies([study("Plan", "")])).toBe("Documents read: Plan.");
  });

  it("reads study findings only from a tool output that carries them", () => {
    expect(studyFindingsFromOutput({ text: "x" })).toEqual([]);
    expect(studyFindingsFromOutput({ studies: [{ documentId: "d", documentName: "D", answer: "A", pages: [], group: null }, { bad: 1 }] })).toHaveLength(1);
  });
});

describe("documentContext", () => {
  it("puts the card first and stops within the bound", () => {
    const long = "word ".repeat(2_000);
    const context = documentContext(
      {
        documentId: "doc",
        documentName: "Trial",
        card: "Title: Trial",
        group: null,
        passages: [
          { page: 1, sectionPath: [], text: "First passage." },
          { page: 2, sectionPath: ["Results"], text: long },
        ],
      },
      1_000,
    );

    expect(context.startsWith("Document: Trial\n\nCard:\nTitle: Trial\n\n[p1]\nFirst passage.")).toBe(true);
    expect(context.length).toBeLessThanOrEqual(1_002);
    expect(context).toContain("[p2] Results");
  });
});

describe("the reader's numbers", () => {
  it("drops a fact or an answer sentence holding a number the document never states", async () => {
    const [finding] = await readEachDocument("What did irrigation change?", [
      source("doc_n", "Numbers report", "With irrigation the yield rose 12%."),
    ]);
    // 37 is in neither the passage nor the card: the sentence and the fact holding it go.
    // What is left is said by its facts, not by the summary written beside them.
    expect(finding?.answer).toBe("Yield rose 12% with irrigation.");
    expect(finding?.facts.map((fact) => fact.statement)).toEqual(["Yield rose 12% with irrigation."]);
    expect(finding?.unverified).toBe(2);
  });

  it("compares numbers by their digits, so separators and decimals match", async () => {
    const { numbersIn, verifyNumbers } = await import("./per-document");
    expect([...numbersIn("1,001 respondents, 4.5% and 2020; 3 waves")]).toEqual(["1001", "45", "2020"]);
    expect(verifyNumbers("It surveyed 1001 people. It ran 9 waves in 2021.", new Set(["1001"]))).toEqual({
      text: "It surveyed 1001 people.",
      dropped: 1,
    });
  });
});

describe("the reader's quotes", () => {
  it("sets a reading aside, after trying it again, when nothing it quotes is the document's", async () => {
    const before = prompts.length;
    const [finding] = await readEachDocument("What did uptake do?", [source("doc_f", "Foreign report", "Uptake rose in the north on 12 December 2025.")]);
    expect(finding).toMatchObject({ relevant: false, answer: "", facts: [], failure: "the reading quotes nothing the document says" });
    expect(prompts.length - before).toBe(PER_DOCUMENT_ATTEMPTS);
  });

  it("drops only the fact whose quote is not the document's", async () => {
    const [finding] = await readEachDocument("What did uptake do?", [source("doc_x", "Mixed report", "Survey 2025\nUptake rose in the\nnorth.")]);
    expect(finding?.answer).toBe("Uptake rose in the north.");
    expect(finding?.facts.map((item) => item.statement)).toEqual(["Uptake rose in the north."]);
    expect(finding?.unverified).toBe(1);
  });

  it("sums up the first facts where the reader wrote no summary", async () => {
    const [finding] = await readEachDocument("What did uptake do?", [source("doc_t", "Terse report", "Uptake rose in the north. It fell in the south.")]);
    expect(finding?.answer).toBe("Uptake rose in the north. It fell in the south.");
  });

  it("drops what slips into a script the document does not use", async () => {
    const [finding] = await readEachDocument("What did uptake do?", [source("doc_s", "Slipping report", "Uptake of 北方 seed rose. It fell in the south.")]);
    expect(finding?.answer).toBe("Uptake of 北方 seed rose.");
    expect(finding?.facts.map((item) => item.statement)).toEqual(["Uptake of 北方 seed rose."]);
  });

  it("compares a quote by its words, in any script", () => {
    const words = statedWords("Yield rose in the north. 增产率");
    expect(quoteStated("Yield ROSE in the south", words)).toBe(true);
    // The document's words in another order are not its words.
    expect(quoteStated("The north rose in yield", words)).toBe(false);
    expect(quoteStated("caller asked to ring back", words)).toBe(false);
    expect(quoteStated("增产率", words)).toBe(true);
    expect(quoteStated("北方降雨", words)).toBe(false);
    expect(quoteStated("n/a", words)).toBe(true);
  });
});

describe("renderFindings with aspects, kinds and counts", () => {
  it("lists the question's parts, marks each fact's part and kind, and counts the documents in code", () => {
    const text = renderFindings(
      [
        {
          documentId: "doc_a",
          documentName: "Orchard trial",
          group: "trial",
          relevant: true,
          answer: "Yield rose.",
          facts: [{ statement: "Growers expect to irrigate more.", quote: "growers expect", page: 2, aspect: 2, kind: "expectation" }],
        },
        { documentId: "doc_b", documentName: "Soil survey", group: "soil", relevant: true, answer: "pH varied.", facts: [] },
      ],
      10,
      { aspects: ["yield", "plans"], counts: true },
    );
    expect(text).toContain("chosen from the collection's 10");
    expect(text).toContain("The question's parts - cover each");
    expect(text).toContain("1. yield; 2. plans");
    expect(text).toContain("- [p2] [part 2] (expectation) Growers expect to irrigate more.");
    expect(text).toContain("The documents that bear on it, counted: 2 documents in 2 folders.");
    expect(text).toContain("1. Orchard trial [folder trial]\n2. Soil survey [folder soil]");
  });
});

describe("a failed reading's second try", () => {
  it("reads half the passages within half the context", async () => {
    const { smallerSource, PER_DOCUMENT_CONTEXT_CHAR_LIMIT } = await import("./per-document");
    const passages = Array.from({ length: 5 }, (_, page) => ({ page, sectionPath: [], text: `p${page}` }));
    const smaller = smallerSource({ documentId: "d", documentName: "D", card: null, group: null, passages });
    expect(smaller.passages.map((passage) => passage.text)).toEqual(["p0", "p1", "p2"]);
    expect(smaller.contextLimit).toBe(Math.floor(PER_DOCUMENT_CONTEXT_CHAR_LIMIT / 2));
  });
});

describe("what a reading keeps", () => {
  const read = (name: string, text = "Uptake rose in the north. Every region reported a rise in uptake over the period.") =>
    readEachDocument("Where did uptake change?", [source(`doc_${name}`, name, text, "study-9")], { aspects: ["regions"] }).then(
      (findings) => findings[0]!,
    );

  it("asks for the facts before the verdict", async () => {
    await read("Topic report");
    const format = formats.at(-1) as { schema?: { properties?: Record<string, unknown> } } | undefined;
    expect(Object.keys(format?.schema?.properties ?? {})).toEqual(["facts", "answer", "premise_issues", "relevant"]);
  });

  it("cuts a reading over its bounds to them rather than failing it", async () => {
    const finding = await read("Long report", "Uptake rose in the north. More detail follows here. Every region reported a rise in uptake over the period.");
    expect(finding.failure).toBeUndefined();
    expect(finding.relevant).toBe(true);
    expect(finding.answer.length).toBeLessThanOrEqual(900);
    expect(finding.answer.endsWith(".")).toBe(true);
    expect(finding.facts[0]).toMatchObject({ statement: "Uptake rose in the north.", page: 4, aspect: 1, kind: "other" });
    expect(finding.facts[0]!.quote.length).toBeLessThanOrEqual(300);
    expect(finding.facts[0]!.quote.startsWith("Uptake rose in the north.")).toBe(true);
  });

  it("keeps a document the reader calls silent silent, even when it listed facts, and counts those", async () => {
    const finding = await read("Doubtful report", "Prepared by: Northwind Research");
    expect(finding).toMatchObject({ relevant: false, answer: "", facts: [], silentWithFacts: true });

    const topic = await read("Topic report");
    expect(topic).toMatchObject({ relevant: false, answer: "", facts: [] });
    expect(topic.silentWithFacts).toBeUndefined();
  });

  it("keeps the facts a reading cut off at its limit had written, without the one it was writing", async () => {
    const finding = await read("Cut report");
    expect(finding.failure).toBeUndefined();
    expect(finding).toMatchObject({ relevant: true, salvaged: true });
    expect(finding.facts.map((fact) => fact.statement)).toEqual(["Uptake rose in the north."]);
    // The reader is shown the document's folder.
    expect(prompts.at(-1)).toContain("Document: Cut report\\nFolder: study-9");
  });
});

describe("readerOutput", () => {
  it("leaves out malformed facts and issues and fills what is missing", async () => {
    const { readerOutput } = await import("./per-document");
    expect(readerOutput("not an object")).toBeNull();
    expect(
      readerOutput({
        facts: [{ statement: "Kept.", page: 2.7 }, { quote: "no statement" }, "text", { statement: " " }],
        premise_issues: [
          { assumption: "It ran in 2020", verdict: "maybe", why: "x" },
          { assumption: "It sampled growers", verdict: "unsupported", why: "not stated" },
          { assumption: "It covered rice", verdict: "contradicted" },
        ],
      }),
    ).toEqual({
      facts: [{ statement: "Kept.", quote: "", page: 2, aspect: 0, kind: "other" }],
      answer: "",
      // Only a contradiction is an issue: a document that does not state something does not refute it.
      premiseIssues: [{ assumption: "It covered rice", verdict: "contradicted", why: "" }],
      relevant: null,
    });
  });

  it("drops the sentence a cut-off answer was writing", async () => {
    const { salvageReading } = await import("./per-document");
    const salvaged = await salvageReading('Here it is: {"facts": [], "answer": "Uptake rose. It fell in the so');
    expect(salvaged?.answer).toBe("Uptake rose.");
    expect(await salvageReading("no json at all")).toBeNull();
    expect(await salvageReading('{"facts": [], "answer": ""}')).toBeNull();
  });
});

describe("reading a long document in sections", () => {
  const passage = (page: number, text: string) => ({ page, sectionPath: ["Results"], text });
  const source = {
    documentId: "doc_manual",
    documentName: "harbour-manual.pdf",
    card: "Prepared by: Example Harbour Authority",
    group: "Manuals",
    passages: [passage(1, "Lantern sales rose by twelve percent.")],
    sections: [[passage(400, "Quay traffic doubled in May.")], [], [passage(900, "Kite festivals moved inland.")]],
  };

  it("reads each section once, the card only with the first, each told its place", () => {
    const parts = sectionSources(source);
    expect(parts.map((part) => part.part)).toEqual([
      { index: 1, of: 3 },
      { index: 2, of: 3 },
      { index: 3, of: 3 },
    ]);
    expect(parts.map((part) => part.card)).toEqual([source.card, null, null]);
    expect(parts[1]!.passages[0]!.page).toBe(400);
    expect(documentContext(parts[2]!)).toContain("This is reading 3 of 3 of this document");
    expect(sectionSources({ ...source, sections: [] })).toHaveLength(1);
  });

  it("merges what the readings found, without repeats, and counts them", () => {
    const fact = (statement: string) => ({ statement, quote: statement, page: 1, aspect: 0, kind: "result" as const });
    const base = { documentId: "doc_manual", documentName: "harbour-manual.pdf" };
    const merged = mergeFindings([
      { ...base, relevant: true, answer: "Sales rose.", facts: [fact("Sales rose 12%.")], premiseIssues: [], pagesShown: [2, 9] },
      { ...base, relevant: false, answer: "", facts: [], pagesShown: [2, 4] },
      { ...base, relevant: true, answer: "Traffic doubled.", facts: [fact("Sales rose 12%."), fact("Traffic doubled.")] },
      { ...base, relevant: false, answer: "", facts: [], failure: "timed out" },
    ]);
    expect(merged.relevant).toBe(true);
    expect(merged.facts.map((item) => item.statement)).toEqual(["Sales rose 12%.", "Traffic doubled."]);
    const inTurn = mergeFindings([
      { ...base, relevant: true, answer: "", facts: [fact("Sales rose."), fact("Costs fell.")] },
      { ...base, relevant: true, answer: "", facts: [fact("Traffic doubled.")] },
    ]);
    expect(inTurn.facts.map((item) => item.statement)).toEqual(["Sales rose.", "Traffic doubled.", "Costs fell."]);
    expect(merged.answer).toBe("Sales rose 12%. Traffic doubled.");
    expect(merged.silentWithFacts).toBeUndefined();
    expect(merged.failure).toBeUndefined();
    expect(merged.sections).toEqual({ read: 4, failed: 1 });
    expect(merged.pagesShown).toEqual([2, 4, 9]);
    const allFailed = mergeFindings([
      { ...base, relevant: false, answer: "", facts: [], failure: "timed out" },
      { ...base, relevant: false, answer: "", facts: [], failure: "timed out" },
    ]);
    expect(allFailed.failure).toBe("timed out");
  });
});

describe("what a finding is summed up by", () => {
  it("gives the first facts as sentences, without one that repeats a page's numbers", () => {
    const fact = (statement: string, page = 1) => ({ statement, page });
    expect(firstFacts([fact("Sales rose 12% in 2025"), fact("In 2025, sales were up 12%."), fact("Sales rose 12% in 2025", 4), fact("Costs fell.")])).toBe(
      "Sales rose 12% in 2025. Sales rose 12% in 2025. Costs fell.",
    );
    expect(firstFacts(Array.from({ length: 20 }, (_, index) => fact(`Finding ${index + 10} stands.`))).split(". ")).toHaveLength(6);
  });

  it("takes out a long form the document does not give", () => {
    const text = "Local QRS planned. Field staff (FS) meet the LMA, the Local Market Authority.";
    expect(withoutGuessedForms("The local QRS (Quick Response Scheme) is planned.", text)).toBe("The local QRS is planned.");
    expect(withoutGuessedForms("A Quick Response Scheme (QRS) is planned.", text)).toBe("A QRS is planned.");
    expect(withoutGuessedForms("Queues shorten as the Quick Response Scheme (QRS) starts.", text)).toBe("Queues shorten as the QRS starts.");
    expect(withoutGuessedForms("The LMA (Local Market Authority) meets field staff (FS).", text)).toBe("The LMA (Local Market Authority) meets field staff (FS).");
    expect(withoutGuessedForms("Sales in the UK (up on last year) rose.", text)).toBe("Sales in the UK (up on last year) rose.");
  });
});

describe("what a reading is shown", () => {
  it("leaves out the card's findings, which are a model's words", () => {
    const text = documentContext({ documentId: "d", documentName: "Field notes", card: "Title: Field notes\nKey findings:\n- Yield rose 90%.", group: null, passages: [] });
    expect(text).toContain("Title: Field notes");
    expect(text).not.toContain("90%");
  });

  it("counts only the passages its room holds whole, so the rest are still to be read", () => {
    const passage = (text: string) => ({ page: 1, sectionPath: [], text });
    const source = { documentId: "d", documentName: "Field notes", card: null, group: null, passages: ["a", "b", "c", "d"].map((letter) => passage(letter.repeat(500))) };
    expect(passagesShown(source, 1_800)).toBe(3);
    expect(passagesShown(source, 10_000)).toBe(4);
    expect(documentContext(source, 1_800)).not.toContain("d".repeat(500));
  });
});

describe("packing a document's further passages into sections", () => {
  it("fills each section to a reading's size and stops at the document's limit", async () => {
    const { packSections } = await import("./tools");
    const passage = (text: string) => ({ page: 1, sectionPath: [], text });
    expect(packSections([passage("a".repeat(600)), passage("b".repeat(600)), passage("c".repeat(600))], undefined, 1300).map((section) => section.length)).toEqual([2, 1]);
    const many = Array.from({ length: 40 }, () => passage("x".repeat(900)));
    expect(packSections(many, undefined, 1000)).toHaveLength(5);
  });
});

describe("fitting findings to a budget", () => {
  it("gives every block what it needs when all fit, and else the same fraction of it", () => {
    const blocks = (sizes: number[]) => sizes.map((size) => ({ size }));
    expect(fairShares(blocks([100, 1_000, 5_000]), 6_100)).toEqual([100, 1_000, 5_000]);
    expect(fairShares(blocks([100, 1_000, 5_000]), 3_050)).toEqual([50, 500, 2_500]);
    expect(fairShares(blocks([600, 600, 600]), 900)).toEqual([300, 300, 300]);
  });

  it("serves the documents whose own work is on the question before those that only touch on it", () => {
    const central = { size: 600 };
    const side = { size: 1_000, side: true };
    expect(fairShares([central, side, side], 2_600)).toEqual([600, 1_000, 1_000]);
    expect(fairShares([central, side, side], 1_600)).toEqual([600, 500, 500]);
    // Those that touch on it keep a quarter of the room.
    expect(fairShares([central, central, side, side], 1_000)).toEqual([375, 375, 125, 125]);
    expect(fairShares([side, side], 1_000)).toEqual([500, 500]);
  });

  it("keeps every document that bears on the question, however many facts they hold", () => {
    const fact = (index: number) => ({ statement: `Finding number ${index} about lanterns.`, quote: "x".repeat(200), page: index, aspect: 0, kind: "result" as const });
    const findings = Array.from({ length: 30 }, (_, index) => ({
      documentId: `doc_${index}`,
      documentName: `report-${index}.pdf`,
      relevant: true,
      answer: `Report ${index} found that lantern sales rose.`,
      facts: Array.from({ length: 16 }, (_, at) => fact(at)),
    }));
    // Facts lose their quotes before any is left out, and every document stays.
    const roomy = renderFindings(findings, undefined, { charBudget: 30_000 });
    expect(roomy.length).toBeLessThan(33_000);
    expect(roomy).not.toContain("x".repeat(200));
    expect(roomy).not.toContain("left out for length");
    const tight = renderFindings(findings, undefined, { charBudget: 12_000 });
    for (let index = 0; index < 30; index += 1) expect(tight).toContain(`report-${index}.pdf (doc_${index})`);
    expect(tight).toContain("left out for length");
  });

  it("leaves a document that found much on the question as much of it as the ones that found little", () => {
    const fact = (index: number) => ({ statement: `Finding number ${index} about lanterns.`, quote: "", page: index, aspect: 0, kind: "result" as const });
    const report = (index: number, facts: number) => ({
      documentId: `doc_${index}`,
      documentName: `report-${index}.pdf`,
      relevant: true,
      answer: `Report ${index} found that lantern sales rose.`,
      facts: Array.from({ length: facts }, (_, at) => fact(at)),
    });
    const findings = [report(0, 60), ...Array.from({ length: 20 }, (_, index) => report(index + 1, 3))];
    const text = renderFindings(findings, undefined, { charBudget: 4_000 });
    const block = text.slice(text.indexOf("report-0.pdf"), text.indexOf("report-1.pdf"));
    expect((block.match(/Finding number/g) ?? []).length).toBeGreaterThan(20);
  });
});

describe("readEachDocument as a tool, with a document filed twice", () => {
  it("reads it once and names its other file", async () => {
    const lines = ["With irrigation the yield rose 12%.", ...Array.from({ length: 40 }, (_, line) => `Plot ${line + 1}: yield measured in week ${line + 3}.`)];
    const filed = (id: string, folder: string) => ({
      document: { id, source_uri: `s3://bucket/${folder}/irrigation-trial.pdf`, folder, summary: "Title: Irrigation trial" },
      chunk: { id: `${id}-1`, document_id: id, page_number: 1, chunk_index: 0, content: lines.join("\n") },
    });
    const files = [filed("doc_trial", "Trials/2021"), filed("doc_trial_copy", "Archive/Trials")];
    const dataset = {
      graphId: "graph",
      nodes: [],
      edges: [],
      communities: [],
      evidence: [],
      documents: files.map((file) => file.document),
      chunks: files.map((file) => file.chunk),
      discardedWindows: [],
      rejectedRecords: [],
      failedDocuments: [],
      runReport: {},
      graphMetrics: {},
    } as unknown as import("../protocol/schema").GraphDataset;
    const { createAskTools } = await import("./tools");
    const tools = createAskTools({ dataset });
    const before = prompts.length;

    const output = (await tools.readEachDocument.execute!(
      { question: "What did irrigation change?", documentIds: ["doc_trial", "doc_trial_copy"] },
      { toolCallId: "fixture", messages: [], context: {} },
    )) as { text: string; studies: { documentId: string; alsoFiledAs?: string[] }[] };

    expect(prompts.slice(before).filter((prompt) => prompt.includes("irrigation-trial.pdf"))).toHaveLength(1);
    expect(output.text).toContain("Read 1 documents one by one: 1 bear on the question");
    expect(output.text).toContain(
      "## irrigation-trial.pdf (doc_trial)\nAlso filed as irrigation-trial.pdf (doc_trial_copy) [folder Archive/Trials] - the same text",
    );
    expect(output.studies).toEqual([expect.objectContaining({ documentId: "doc_trial", alsoFiledAs: ["irrigation-trial.pdf [folder Archive/Trials]"] })]);
  });
});

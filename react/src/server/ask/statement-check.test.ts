import type { LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { simulateReadableStream } from "ai";
import { MockLanguageModelV4 } from "ai/test";
import { beforeEach, describe, expect, it, vi } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import type { AskModel } from "./model";
import { statementsOf } from "./statements";

/** Answers each call by what it is asked: the sorting, or one statement's check. */
let reply: (instructions: string, prompt: string) => string = () => "";
const prompts: string[] = [];

const languageModel = new MockLanguageModelV4({
  doStream: async ({ prompt }) => {
    const system = prompt.filter((message) => message.role === "system").map((message) => String(message.content)).join("\n");
    const user = JSON.stringify(prompt.filter((message) => message.role === "user"));
    prompts.push(user);
    return {
      stream: simulateReadableStream<LanguageModelV4StreamPart>({
        chunks: [
          { type: "text-start", id: "1" },
          { type: "text-delta", id: "1", delta: reply(system, user) },
          { type: "text-end", id: "1" },
          {
            type: "finish",
            finishReason: { unified: "stop", raw: undefined },
            usage: { inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined }, outputTokens: { total: 1, text: 1, reasoning: undefined } },
          },
        ],
      }),
    };
  },
});
vi.mock("./model", async (importOriginal) => {
  const original = await importOriginal<typeof import("./model")>();
  return { ...original, resolveAskModel: (): AskModel => ({ languageModel, provider: "openai", modelId: "writer", billed: false, structuredOptions: {} }) };
});
const { asidesIn, checkStatements, checkStudies, citedPages, correctionIn, evidenceFinder } = await import("./statement-check");

const dataset = {
  graphId: "g",
  nodes: [],
  edges: [],
  communities: [],
  evidence: [],
  documents: [
    { id: "doc_survey", filename: "Survey.pptx" },
    { id: "doc_other", filename: "Other.pptx" },
  ],
  chunks: [
    { id: "c1", document_id: "doc_survey", page_number: 4, chunk_index: 0, text: "Awareness of Product Alpha is low at 59%." },
    { id: "c2", document_id: "doc_survey", page_number: 4, chunk_index: 1, text: "Familiarity is unchanged since launch." },
    { id: "c3", document_id: "doc_survey", page_number: 9, chunk_index: 2, text: "Orchard budget and staffing." },
    { id: "c4", document_id: "doc_other", page_number: 4, chunk_index: 0, text: "Awareness of Product Alpha is unchanged since launch." },
  ],
} as unknown as GraphDataset;
const evidence = ["### Survey.pptx (doc_survey)\n- [p4] (result) Awareness of Product Alpha is low. - \"low at 59%\""];
const answer = "Awareness and familiarity are both unchanged since launch.\n\n- Region South, which was not asked about, grew by 3%.";
const args = { dataset, question: "How has awareness developed?", answer, evidence, documentIds: new Set(["doc_survey"]) };

describe("asidesIn", () => {
  it("takes out what is named an aside, and nothing when no statement is named as asked", () => {
    expect([...asidesIn("Thoughts.\n1 ASKED\n2. ASIDE\n3 SUPPORT\n9 ASIDE", 3)]).toEqual([1]);
    expect(asidesIn("1 ASIDE\n2 ASIDE", 2).size).toBe(0);
    expect(asidesIn("", 2).size).toBe(0);
  });
});

describe("correctionIn", () => {
  const statement = "Awareness reached 59% in Region North and is unchanged since launch.";
  const said = (verdict: string, corrected: string) => `CLAIMS:\n- one\nVERDICT: ${verdict}\nCORRECTED: ${corrected}`;

  it("takes a correction of what the evidence contradicts", () => {
    const corrected = "Awareness reached 59% in Region North and fell since launch.";
    expect(correctionIn(said("WRONG", corrected), statement, "")).toBe(corrected);
  });

  it("keeps a statement that holds or that the evidence shown does not cover", () => {
    expect(correctionIn(said("SUPPORTED", "Awareness fell in Region North over time."), statement, "")).toBeNull();
    expect(correctionIn(said("NOT COVERED", "Awareness fell in Region North over time."), statement, "")).toBeNull();
  });

  it("only takes out what the evidence does not bear out", () => {
    expect(correctionIn(said("UNSUPPORTED", "Awareness reached 59% in Region North."), statement, "")).toBe("Awareness reached 59% in Region North.");
    expect(correctionIn(said("UNSUPPORTED", "Awareness reached 59% among nurses who prescribe weekly."), statement, "")).toBeNull();
  });

  it("refuses a note on the evidence, a number from nowhere and a stub", () => {
    expect(correctionIn(said("WRONG", "The evidence does not show that awareness is unchanged since launch."), statement, "")).toBeNull();
    expect(correctionIn(said("WRONG", "Awareness reached 61% in Region North and is unchanged since launch."), statement, "")).toBeNull();
    expect(correctionIn(said("WRONG", "Awareness reached 61% in Region North and is unchanged since launch."), statement, "61% in Region North")).not.toBeNull();
    expect(correctionIn(said("WRONG", "None."), statement, "")).toBeNull();
  });
});

describe("evidenceFinder", () => {
  it("shows the whole page a statement rests on, from the documents read only", () => {
    const found = evidenceFinder(dataset, evidence, new Set(["doc_survey"]))(statementsOf(answer)[0]!);
    expect(found).toContain("=== Survey.pptx p4\nAwareness of Product Alpha is low at 59%.\nFamiliarity is unchanged since launch.");
    expect(found).toContain("- Survey.pptx: [p4] (result) Awareness of Product Alpha is low.");
    expect(found).not.toContain("Other.pptx");
  });

  it("reads the pages a statement cites", () => {
    expect([...citedPages("As shown (p. 4, 6; pp. 12-14) and on page 20, 30% did.")]).toEqual([4, 6, 12, 14, 20, 30]);
    expect(citedPages("It fell by 3% in 2031.").size).toBe(0);
  });
});

describe("checkStatements", () => {
  beforeEach(() => {
    prompts.length = 0;
  });

  it("corrects a slip and takes out what was not asked for, leaving the rest", async () => {
    reply = (instructions) =>
      instructions.includes("numbered statements") ? "1 ASKED\n2 ASIDE" : "CLAIMS:\n- low, not unchanged\nVERDICT: WRONG\nCORRECTED: Awareness is low and familiarity is unchanged since launch.";
    const checked = await checkStatements(args);
    expect(checked.answer).toBe("Awareness is low and familiarity is unchanged since launch.");
    expect(checked.takenOut).toEqual(["Region South, which was not asked about, grew by 3%."]);
    expect(checked.corrected).toHaveLength(1);
  });

  it("keeps the answer as written when every call fails", async () => {
    reply = () => {
      throw new Error("engine unavailable");
    };
    expect((await checkStatements(args)).answer).toBe(answer);
  });

  it("keeps the answer as written when the graph cannot be searched", async () => {
    reply = () => "1 ASIDE";
    expect((await checkStatements({ ...args, dataset: {} as GraphDataset })).answer).toBe(answer);
  });
});

describe("checkStudies", () => {
  const { answer: _, ...checking } = args;
  const study = (documentId: string, documentName: string, answer: string) => ({ documentId, documentName, group: null, answer, pages: [4] });

  it("checks each finding against its own document only, and keeps the name of one with nothing left", async () => {
    prompts.length = 0;
    reply = (instructions) => (instructions.includes("numbered statements") ? "1 ASKED\n2 ASIDE" : "VERDICT: SUPPORTED");
    const checked = await checkStudies({ ...checking, documentIds: new Set(["doc_survey", "doc_other"]) }, [
      study("doc_survey", "Survey.pptx", "Awareness of Product Alpha is low at 59%."),
      study("doc_other", "Other.pptx", "Orchards in Region South grew by a third."),
    ]);
    expect(checked.map((item) => item.answer)).toEqual(["Awareness of Product Alpha is low at 59%.", ""]);
    const checks = prompts.filter((prompt) => prompt.includes("The statement stands under"));
    expect(checks).toHaveLength(1);
    expect(checks[0]).toContain("The statement stands under: Survey.pptx");
    expect(checks[0]).not.toContain("=== Other.pptx");
  });

  it("keeps every finding as read when the check fails", async () => {
    reply = () => {
      throw new Error("engine unavailable");
    };
    const studies = [study("doc_survey", "Survey.pptx", "Awareness of Product Alpha is low at 59%.")];
    expect(await checkStudies(checking, studies)).toEqual(studies);
  });
});

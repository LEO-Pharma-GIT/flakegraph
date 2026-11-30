import type { LanguageModelV4StreamPart } from "@ai-sdk/provider";
import { simulateReadableStream } from "ai";
import { MockLanguageModelV4 } from "ai/test";
import { describe, expect, it, vi } from "vitest";
import type { AskModel } from "./model";

let replies: string[] = [];
// How each scripted reply ends; "stop" when none is given.
let finishes: ("stop" | "length")[] = [];
const prompts: string[] = [];

function scriptedModel(): AskModel {
  const languageModel = new MockLanguageModelV4({
    doStream: async ({ prompt }) => {
      prompts.push(JSON.stringify(prompt));
      const reply = replies.shift();
      if (reply === undefined) throw new Error("no reply");
      return {
        stream: simulateReadableStream<LanguageModelV4StreamPart>({
          chunks: [
            { type: "text-start", id: "1" },
            { type: "text-delta", id: "1", delta: reply },
            { type: "text-end", id: "1" },
            {
              type: "finish",
              finishReason: { unified: finishes.shift() ?? "stop", raw: undefined },
              usage: {
                inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined },
                outputTokens: { total: 1, text: 1, reasoning: undefined },
              },
            },
          ],
        }),
      };
    },
  });
  return { languageModel, provider: "openai", modelId: "writer", billed: false, structuredOptions: {} };
}

vi.mock("./model", async (importOriginal) => {
  const original = await importOriginal<typeof import("./model")>();
  return { ...original, resolveAskModel: () => scriptedModel() };
});

const { checkAnswer, evidenceFromOutput, readOneByOne } = await import("./answer-check");
const evidence = ["## Orchard trial\n- (expectation) Growers expect to irrigate more. - \"growers expect\""];

describe("checkAnswer", () => {
  it("returns the answer as corrected and completed from the evidence", async () => {
    prompts.length = 0;
    replies = ["Growers expect to irrigate more, the orchard trial found."];
    const text = await checkAnswer({ question: "What do growers do?", answer: "Growers irrigate more, the orchard trial found.", evidence });
    expect(text).toBe("Growers expect to irrigate more, the orchard trial found.");
    expect(prompts[0]).toContain("Growers expect to irrigate more.");
  });

  it("keeps the answer when the check lost most of it, was cut off or failed", async () => {
    const answer = "Growers irrigate more, the orchard trial found, and they plan to replant.";
    replies = ["Short."];
    expect(await checkAnswer({ question: "Q?", answer, evidence })).toBe(answer);

    replies = ["Growers expect to irrigate more, the orchard trial found, and they plan to re"];
    finishes = ["length"];
    expect(await checkAnswer({ question: "Q?", answer, evidence })).toBe(answer);

    replies = [];
    expect(await checkAnswer({ question: "Q?", answer, evidence })).toBe(answer);
  });

  it("keeps the answer when the check wrote notes on it instead", async () => {
    const answer = "# Growers\nThey irrigate more.\n# Limits\nOne trial.";
    replies = ["Let me check the answer. The first section says they irrigate more, which the trial supports."];
    expect(await checkAnswer({ question: "Q?", answer, evidence })).toBe(answer);

    replies = [`${"The trial supports the first section, so keep it. ".repeat(4)}\n# Growers\nThey irrigate more.\n# Limits\nOne trial.`];
    expect(await checkAnswer({ question: "Q?", answer, evidence })).toBe(answer);

    replies = ["# Growers\nThey expect to irrigate more.\n# Limits\nOne trial."];
    expect(await checkAnswer({ question: "Q?", answer, evidence })).toContain("They expect to irrigate more.");
  });

  it("takes as evidence everything a tool showed the writer, and checks only answers from one-by-one readings", () => {
    expect(evidenceFromOutput({ text: "Read 3 documents", studies: [] })).toBe("Read 3 documents");
    expect(
      evidenceFromOutput({
        passages: [{ documentName: "Survey.pdf", pageNumber: 4, text: "Soil pH 6.1" }],
        citations: [{ documentName: "Notes.docx", quote: "Prepared by Example Research" }],
      }),
    ).toBe("Survey.pdf p4: Soil pH 6.1\nNotes.docx: Prepared by Example Research");
    expect(evidenceFromOutput({ passages: [] })).toBeNull();
    expect(readOneByOne({ text: "Read 3 documents", studies: [] })).toBe(true);
    expect(readOneByOne({ text: "Cards", documentIds: [] })).toBe(false);
  });
});

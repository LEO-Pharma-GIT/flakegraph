import { MockLanguageModelV4 } from "ai/test";
import { describe, expect, it, vi } from "vitest";
import type { AskModel } from "./model";

let reply: string | Error = "";

function scriptedModel(): AskModel {
  const languageModel = new MockLanguageModelV4({
    doGenerate: async () => {
      if (reply instanceof Error) {
        throw reply;
      }
      return {
        content: [{ type: "text", text: reply }],
        finishReason: { unified: "stop", raw: undefined },
        usage: {
          inputTokens: { total: 1, noCache: 1, cacheRead: undefined, cacheWrite: undefined },
          outputTokens: { total: 1, text: 1, reasoning: undefined },
        },
        warnings: [],
      };
    },
  });
  return { languageModel, provider: "openai", modelId: "llm-interactive", billed: false, structuredOptions: {} };
}

vi.mock("./model", async (importOriginal) => {
  const original = await importOriginal<typeof import("./model")>();
  return { ...original, resolveAskModel: () => scriptedModel() };
});

const { classifyQuestion, EMPTY_FILTER, scopeNote, spansDocuments } = await import("./question-scope");

describe("classifyQuestion", () => {
  it("returns the scope, the assumptions, whether the question counts, its entities and its record filter", async () => {
    reply = JSON.stringify({
      scope: "several_documents",
      assumptions: ["Both trials measured yield"],
      counts: false,
      entities: ["drip irrigation", " "],
      phrasings: ["harvest per hectare"],
      filter: { organizations: ["Field Lab"], role: "author", places: [], from_year: 2020, to_year: null, samples: [] },
    });
    const scope = await classifyQuestion("How did yield differ between the two trials?");

    expect(scope).toEqual({
      scope: "several_documents",
      assumptions: ["Both trials measured yield"],
      counts: false,
      entities: ["drip irrigation"],
      aspects: [],
      phrasings: ["harvest per hectare"],
      filter: { ...EMPTY_FILTER, organizations: ["Field Lab"], role: "author", fromYear: 2020 },
    });
    expect(spansDocuments(scope)).toBe(true);
  });

  it("keeps a reply that lists more aspects than asked, cut to the limit", async () => {
    const aspects = ["north on yield", "north on cost", "south on yield", "south on cost", "east on yield", "east on cost", "the comparison"];
    reply = JSON.stringify({ scope: "several_documents", assumptions: [], counts: false, aspects, filter: { places: ["North", "South", "East"] } });
    const scope = await classifyQuestion("How did yield and cost differ between the north, south and east trials?");

    expect(scope.scope).toBe("several_documents");
    expect(scope.aspects).toEqual(aspects.slice(0, 6));
    expect(scope.filter.places).toEqual(["North", "South", "East"]);
  });

  it("keeps a reply that lists more or longer assumptions than asked, cut to the limits", async () => {
    const assumptions = ["a", "b", "c", "d", "e", "f"].map((name) => `Trial ${name} measured yield${" again".repeat(60)}`);
    reply = JSON.stringify({ scope: "several_documents", assumptions, counts: true });
    const scope = await classifyQuestion("How many trials measured yield?");

    expect(scope.scope).toBe("several_documents");
    expect(scope.counts).toBe(true);
    expect(scope.assumptions).toHaveLength(5);
    expect(scope.assumptions.every((item) => item.length <= 240)).toBe(true);
  });

  it("answers other when the model fails, which changes nothing downstream", async () => {
    reply = new Error("engine unavailable");
    const scope = await classifyQuestion("What is a trial?");

    expect(scope).toEqual({ scope: "other", assumptions: [], counts: false, entities: [], aspects: [], phrasings: [], filter: EMPTY_FILTER });
    expect(spansDocuments(scope)).toBe(false);
    expect(scopeNote(scope)).toBeNull();
  });
});

describe("scopeNote", () => {
  it("names the assumptions to check, the documents to cover and the unit to count", () => {
    const note =
      scopeNote({ scope: "collection", assumptions: ["A pilot study exists"], counts: true, entities: [], aspects: [], phrasings: [], filter: EMPTY_FILTER }) ?? "";

    expect(note).toContain("- A pilot study exists");
    expect(note).toContain("say so in your first sentence");
    expect(note).toContain("account for every document");
    expect(note).toContain("whether you counted documents or folders");
  });
});

describe("the classifier's schema", () => {
  it("requires every field of every object, as strict structured outputs insist", async () => {
    const { SCOPE_OUTPUT } = await import("./question-scope");
    const optional: string[] = [];
    const walk = (node: unknown, path: string) => {
      if (!node || typeof node !== "object") return;
      const value = node as { type?: unknown; properties?: Record<string, unknown>; required?: string[] };
      if (value.type === "object" && value.properties) {
        for (const key of Object.keys(value.properties)) if (!value.required?.includes(key)) optional.push(`${path}.${key}`);
      }
      for (const [key, child] of Object.entries(node)) walk(child, `${path}.${key}`);
    };
    const schema = (await SCOPE_OUTPUT.jsonSchema) as { properties?: { filter?: { properties?: object } } };
    expect(Object.keys(schema.properties?.filter?.properties ?? {})).toContain("organizations");
    walk(schema, "$");
    expect(optional).toEqual([]);
  });
});

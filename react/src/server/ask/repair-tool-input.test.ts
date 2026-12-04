import { asSchema, InvalidToolInputError, NoSuchToolError, type FlexibleSchema } from "ai";
import { describe, expect, it, vi } from "vitest";
import type { GraphDataset } from "../protocol/schema";
import { repairToolInput } from "./repair-tool-input";
import { createAskTools } from "./tools";

vi.mock("./model", () => ({ resolveAskModel: () => null, probeAskModel: async () => null }));

const dataset = {
  graphId: "g",
  nodes: [],
  edges: [],
  communities: [],
  documents: [],
  chunks: [],
  evidence: [],
  runReport: {},
  graphMetrics: {},
  discardedWindows: [],
  rejectedRecords: [],
  failedDocuments: [],
} as unknown as GraphDataset;
const tools = createAskTools({ dataset });
const schemaOf = (name: string) => asSchema(tools[name as keyof typeof tools].inputSchema as FlexibleSchema<unknown>);

/** The repair the agent makes of a call, and whether the tool's own schema then takes it. */
async function repair(toolName: keyof typeof tools, input: unknown, error: Error = refused(toolName)) {
  const repaired = await repairToolInput({
    toolCall: { type: "tool-call", toolCallId: "c1", toolName, input: JSON.stringify(input) },
    tools,
    inputSchema: async ({ toolName: name }) => schemaOf(name).jsonSchema,
    error: error as InvalidToolInputError,
    instructions: undefined,
    system: undefined,
    messages: [],
  });
  if (!repaired) {
    return null;
  }
  const mended: unknown = JSON.parse(repaired.input);
  const valid = await schemaOf(toolName).validate?.(mended);
  return { input: mended, valid: valid?.success };
}

const refused = (toolName: string) => new InvalidToolInputError({ toolName, toolInput: "{}", cause: new Error("invalid") });

describe("a tool call refused for its form", () => {
  it("takes a data table named by its id field and groups sent as JSON text", async () => {
    // As a model sent it, naming the table as findDataColumns does.
    const repaired = await repair("queryDataTable", { tableId: "data_table_1", groupBy: '["wave","country"]', measure: "count" });

    expect(repaired).toEqual({ input: { table: "data_table_1", groupBy: ["wave", "country"], measure: "count" }, valid: true });
  });

  it("takes the text a model sends as a search tool's query for the one field the tool requires", async () => {
    const repaired = await repair("sqlDataTables", { query: "SELECT wave, COUNT(*) FROM t GROUP BY 1" });

    expect(repaired).toEqual({ input: { sql: "SELECT wave, COUNT(*) FROM t GROUP BY 1" }, valid: true });
    // Two fields it does not know: which one was meant is not guessed.
    expect(await repair("sqlDataTables", { query: "SELECT 1", text: "SELECT 2" })).toBeNull();
  });

  it("parses filters, numbers and flags sent as JSON text, inside lists too", async () => {
    const repaired = await repair("queryDataTable", {
      table: "t",
      measure: "share",
      columns: ["q1"],
      filters: ['{"column":"wave","op":"in","values":[1]}'],
      bins: "5",
      weighted: "true",
    });

    expect(repaired?.valid).toBe(true);
    expect(repaired?.input).toMatchObject({ filters: [{ column: "wave", op: "in", values: [1] }], bins: 5, weighted: true });
  });

  it("leaves text a field takes as text, and a name the input also gives", async () => {
    // A query is text, even text that reads as JSON.
    expect(await repair("findDocuments", { query: "[1]" })).toBeNull();
    // Both names given: which one was meant is not guessed.
    expect(await repair("queryDataTable", { table: "t", tableId: "u", measure: "count" })).toBeNull();
  });

  it("leaves a call to a tool the step does not have to fail as before", async () => {
    const unknown = new NoSuchToolError({ toolName: "findDocuments" });

    expect(await repair("findDocuments", { query: "x" }, unknown)).toBeNull();
  });
});

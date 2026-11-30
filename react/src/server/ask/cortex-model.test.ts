import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { generateText } from "ai";
import { afterEach, describe, expect, it, vi } from "vitest";
import { refusesForcedTool, snowflakeCortexModel } from "./model";

const STRUCTURED = { providerOptions: { openai: { reasoningEffort: "none" } } };

function tokenFile(): string {
  const path = join(mkdtempSync(join(tmpdir(), "cortex-")), "token");
  writeFileSync(path, "service-token\n");
  return path;
}

function messageReply(text: string): Response {
  return new Response(
    JSON.stringify({
      id: "msg_1",
      type: "message",
      role: "assistant",
      model: "claude-sonnet-5-5",
      content: [{ type: "text", text }],
      stop_reason: "end_turn",
      usage: { input_tokens: 3, output_tokens: 2 },
    }),
    { status: 200, headers: { "content-type": "application/json" } },
  );
}

describe("Ask on Snowflake Cortex", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("sends Claude to the Messages API with the service token", async () => {
    const requests: Request[] = [];
    vi.stubGlobal("fetch", async (input: RequestInfo | URL, init?: RequestInit) => {
      requests.push(new Request(input, init));
      return messageReply("Copenhagen");
    });
    const model = snowflakeCortexModel(
      { SNOWFLAKE_HOST: "acct.snowflakecomputing.com", FLAKEGRAPH_SNOWFLAKE_TOKEN_PATH: tokenFile() },
      "claude-sonnet-5-5",
      STRUCTURED,
    )!;

    const result = await generateText({ model: model.languageModel, prompt: "Capital of Denmark?" });

    expect(model.api).toBe("anthropic");
    expect(model.structuredOptions).toEqual({});
    expect(result.text).toBe("Copenhagen");
    expect(requests[0]?.url).toBe("https://acct.snowflakecomputing.com/api/v2/cortex/v1/messages");
    expect(requests[0]?.headers.get("authorization")).toBe("Bearer service-token");
    expect(requests[0]?.headers.get("x-snowflake-authorization-token-type")).toBe("OAUTH");
    expect(requests[0]?.headers.get("x-api-key")).toBeNull();
  });

  it("keeps other Cortex models on Chat Completions", () => {
    const model = snowflakeCortexModel({ SNOWFLAKE_HOST: "acct.snowflakecomputing.com" }, "mistral-large2", STRUCTURED)!;

    expect(model.api).toBe("openai");
    expect(model.structuredOptions).toBe(STRUCTURED);
  });

  it("offers a step's one tool to Claude without forcing it, and forces it elsewhere", () => {
    const env = { SNOWFLAKE_HOST: "acct.snowflakecomputing.com" };
    expect(refusesForcedTool(snowflakeCortexModel(env, "claude-sonnet-5-5", STRUCTURED)!)).toBe(true);
    expect(refusesForcedTool(snowflakeCortexModel(env, "llama4-maverick", STRUCTURED)!)).toBe(false);
  });
});

import { afterEach, describe, expect, it, vi } from "vitest";
import { createPolledAskFetch, polledAskFetch } from "./polled-ask-fetch";

/** Polls quick enough for a test, on real timers. */
const quick = createPolledAskFetch({ pollMs: 5, pollTimeoutMs: 200, attempts: 4 });

afterEach(() => vi.unstubAllGlobals());

describe("polledAskFetch", () => {
  it("starts a job and returns, as one response, what its polls stream", async () => {
    const polls = [
      { status: null, contentType: null, text: "", next: 0, done: false },
      { status: 200, contentType: "text/event-stream", text: "data: a\n\n", next: 9, done: false },
      { status: 200, contentType: "text/event-stream", text: "data: b\n\n", next: 18, done: true },
    ];
    const calls: string[] = [];
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string, init?: RequestInit) => {
        calls.push(`${init?.method ?? "GET"} ${url}`);
        if (url.endsWith("/api/ask/jobs")) return Response.json({ jobId: "job-1" }, { status: 202 });
        return Response.json(polls.shift());
      }),
    );
    vi.useFakeTimers({ shouldAdvanceTime: true, advanceTimeDelta: 200 });
    try {
      const response = await polledAskFetch("http://console/api/ask", { method: "POST", body: "{}" });
      expect(response.status).toBe(200);
      expect(response.headers.get("content-type")).toBe("text/event-stream");
      expect(await response.text()).toBe("data: a\n\ndata: b\n\n");
    } finally {
      vi.useRealTimers();
    }
    expect(calls[0]).toBe("POST http://console/api/ask/jobs");
    expect(calls.slice(1).every((call) => call.startsWith("GET http://console/api/ask/jobs/job-1?after="))).toBe(true);
  });

  it("returns the refusal when the job cannot start", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ error: "busy" }, { status: 429 })));
    const response = await polledAskFetch("http://console/api/ask", { method: "POST", body: "{}" });
    expect(response.status).toBe(429);
  });

  it("keeps polling past polls that bring nothing new", async () => {
    // The answer pauses while the model reads: most polls find no new text.
    const polls = [
      { status: 200, contentType: "text/event-stream", text: "data: a\n\n", next: 9, done: false },
      { status: 200, contentType: "text/event-stream", text: "", next: 9, done: false },
      { status: 200, contentType: "text/event-stream", text: "", next: 9, done: false },
      { status: 200, contentType: "text/event-stream", text: "data: b\n\n", next: 18, done: false },
      { status: 200, contentType: "text/event-stream", text: "", next: 18, done: false },
      { status: 200, contentType: "text/event-stream", text: "", next: 18, done: true },
    ];
    vi.stubGlobal("fetch", jobFetch(() => Response.json(polls.shift())));
    const response = await quick("http://console/api/ask", { method: "POST", body: "{}" });
    expect(await response.text()).toBe("data: a\n\ndata: b\n\n");
    expect(polls).toHaveLength(0);
  });

  it("rides out polls the ingress drops", async () => {
    const replies: (() => Response)[] = [
      () => Response.json({ status: 200, contentType: "text/event-stream", text: "data: a\n\n", next: 9, done: false }),
      () => new Response("upstream timed out", { status: 504 }),
      () => {
        throw new TypeError("Failed to fetch");
      },
      () => Response.json({ status: 200, contentType: "text/event-stream", text: "data: b\n\n", next: 18, done: true }),
    ];
    vi.stubGlobal("fetch", jobFetch(() => replies.shift()!()));
    const response = await quick("http://console/api/ask", { method: "POST", body: "{}" });
    expect(await response.text()).toBe("data: a\n\ndata: b\n\n");
  });

  it("gives up on a poll that never answers and tries again", async () => {
    let call = 0;
    vi.stubGlobal(
      "fetch",
      jobFetch((init) => {
        call += 1;
        if (call === 2) {
          // Held open without a reply until the poll's own deadline aborts it.
          return new Promise<Response>((_, reject) =>
            init?.signal?.addEventListener("abort", () => reject(init.signal?.reason)),
          );
        }
        return Response.json(
          call === 1
            ? { status: 200, contentType: "text/event-stream", text: "data: a\n\n", next: 9, done: false }
            : { status: 200, contentType: "text/event-stream", text: "data: b\n\n", next: 18, done: true },
        );
      }),
    );
    const response = await quick("http://console/api/ask", { method: "POST", body: "{}" });
    expect(await response.text()).toBe("data: a\n\ndata: b\n\n");
    expect(call).toBe(3);
  });

  it("ends the answer with an error once its job is gone", async () => {
    const replies: (() => Response)[] = [
      () => Response.json({ status: 200, contentType: "text/event-stream", text: "data: a\n\n", next: 9, done: false }),
      () => Response.json({ error: "No such question." }, { status: 404 }),
    ];
    vi.stubGlobal("fetch", jobFetch(() => replies.shift()!()));
    const response = await quick("http://console/api/ask", { method: "POST", body: "{}" });
    await expect(response.text()).rejects.toThrow(/no longer|ask again/i);
  });

  it("ends the answer with an error when polls keep failing", async () => {
    let polls = 0;
    vi.stubGlobal(
      "fetch",
      jobFetch(() => {
        polls += 1;
        return polls === 1
          ? Response.json({ status: 200, contentType: "text/event-stream", text: "data: a\n\n", next: 9, done: false })
          : new Response("bad gateway", { status: 502 });
      }),
    );
    const response = await quick("http://console/api/ask", { method: "POST", body: "{}" });
    await expect(response.text()).rejects.toThrow(/could not be followed/i);
    expect(polls).toBeLessThan(20);
  });
});

/** A fetch that starts job "job-1" and answers each poll with `poll`. */
function jobFetch(poll: (init?: RequestInit) => Response | Promise<Response>) {
  return vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/api/ask/jobs")) return Response.json({ jobId: "job-1" }, { status: 202 });
    if (init?.method === "DELETE") return new Response(null, { status: 204 });
    return poll(init);
  });
}

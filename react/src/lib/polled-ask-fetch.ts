/**
 * A `fetch` for the Ask panel's chat transport that answers through a polled
 * job instead of one long request, for consoles whose ingress cuts requests
 * short (Snowflake's ends every request after about 90 seconds).
 *
 * `POST /api/ask` becomes `POST /api/ask/jobs`; the response it returns is
 * built from polls of `GET /api/ask/jobs/{id}`, byte for byte what the direct
 * request would have streamed, so the transport parses it unchanged. Stopping
 * the answer stops the job.
 *
 * Each poll is short, so no request comes near the ingress limit, and the
 * answer survives what that ingress does to a few of them: a poll that fails
 * or hangs is retried, and only a run of failures, or a job the console no
 * longer has, ends the answer - with an error the panel shows, never an
 * answer left waiting.
 */

export interface PollTiming {
  /** Between polls, and the first wait before a failed poll is retried (doubling after). */
  pollMs: number;
  /** A poll gets this long to answer before it is abandoned and tried again. */
  pollTimeoutMs: number;
  /** Polls that may fail in a row before the answer is given up. */
  attempts: number;
}

const TIMING: PollTiming = { pollMs: 1_000, pollTimeoutMs: 20_000, attempts: 6 };

interface Progress {
  status: number | null;
  contentType: string | null;
  text: string;
  next: number;
  done: boolean;
}

/** A failure that retrying cannot mend. */
class FinalPollError extends Error {}

const sleep = (ms: number, signal?: AbortSignal | null) =>
  new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener("abort", () => {
      clearTimeout(timer);
      reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
    });
  });

/** One poll, abandoned after `timeoutMs`; a `FinalPollError` is not worth retrying. */
async function pollOnce(url: string, headers: Headers, signal: AbortSignal | null, timeoutMs: number): Promise<Progress> {
  const deadline = AbortSignal.timeout(timeoutMs);
  const response = await fetch(url, { headers, signal: signal ? AbortSignal.any([signal, deadline]) : deadline });
  if (response.status === 404) {
    throw new FinalPollError("The console no longer has this answer (it may have restarted); ask again.");
  }
  if (response.status === 401 || response.status === 403) {
    throw new FinalPollError(`The answer could not be followed (${response.status}); sign in again and ask again.`);
  }
  if (!response.ok) {
    throw new Error(`The answer could not be followed (${response.status}).`);
  }
  return (await response.json()) as Progress;
}

/** The polled `fetch`, with its timing; `polledAskFetch` is the console's. */
export const createPolledAskFetch = (timing: PollTiming = TIMING): typeof fetch => async (input, init) => {
  const { pollMs, pollTimeoutMs, attempts } = timing;
  const url = typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
  const base = url.replace(/\/api\/ask(?:\?.*)?$/, "");
  const headers = new Headers(init?.headers);
  const signal = init?.signal ?? null;
  const started = await fetch(`${base}/api/ask/jobs`, { method: "POST", headers, body: init?.body, signal });
  if (!started.ok) {
    return started;
  }
  const { jobId } = (await started.json()) as { jobId: string };
  const jobUrl = `${base}/api/ask/jobs/${encodeURIComponent(jobId)}`;
  const cancel = () => void fetch(jobUrl, { method: "DELETE", headers }).catch(() => undefined);
  signal?.addEventListener("abort", cancel);

  /** A poll, retried through the failures an ingress causes; only the user's stop is not retried. */
  const poll = async (after: number): Promise<Progress> => {
    for (let attempt = 1; ; attempt += 1) {
      try {
        return await pollOnce(`${jobUrl}?after=${after}`, headers, signal, pollTimeoutMs);
      } catch (error) {
        if (signal?.aborted || error instanceof FinalPollError || attempt >= attempts) {
          throw error;
        }
        await sleep(pollMs * 2 ** (attempt - 1), signal);
      }
    }
  };

  // The status and type of the answer's response are known once it starts.
  let first = await poll(0);
  while (first.status == null && !first.done) {
    await sleep(pollMs, signal);
    first = await poll(0);
  }
  const status = first.status ?? 500;
  const encoder = new TextEncoder();
  let next = first.next;
  const body = new ReadableStream<Uint8Array>({
    start(controller) {
      if (first.text) controller.enqueue(encoder.encode(first.text));
      if (first.done) controller.close();
    },
    // A pull that enqueues nothing is not called again, so it polls until
    // the answer has moved on: while the model reads, most polls bring nothing.
    async pull(controller) {
      try {
        for (;;) {
          await sleep(pollMs, signal);
          const progress = await poll(next);
          next = progress.next;
          if (progress.text) controller.enqueue(encoder.encode(progress.text));
          if (progress.done) {
            controller.close();
            return;
          }
          if (progress.text) return;
        }
      } catch (error) {
        controller.error(error);
      }
    },
    cancel,
  });
  return new Response(first.done && !first.text ? null : body, {
    status,
    headers: { "content-type": first.contentType ?? "text/event-stream" },
  });
};

export const polledAskFetch: typeof fetch = createPolledAskFetch();

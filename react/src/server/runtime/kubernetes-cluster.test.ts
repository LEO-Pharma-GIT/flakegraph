import { tmpdir } from "node:os";
import { Effect } from "effect";
import { afterEach, describe, expect, it, vi } from "vitest";
import { KubernetesRuntime } from "./kubernetes";

type Context = { setSignal(signal: AbortSignal): void };
type Options = { middleware: Array<{ pre(context: Context): Promise<Context> }> };

const api = vi.hoisted(() => ({ calls: [] as string[], inflight: 0, most: 0, signals: [] as AbortSignal[], hang: false }));

vi.mock("@kubernetes/client-node", () => {
  async function answer<T>(name: string, options: Options, value: T): Promise<T> {
    api.calls.push(name);
    let signal: AbortSignal | null = null;
    await options.middleware[0]!.pre({ setSignal: (given) => (signal = given) });
    api.signals.push(signal!);
    api.inflight += 1;
    api.most = Math.max(api.most, api.inflight);
    try {
      if (api.hang) {
        return await new Promise<T>((_, reject) => signal!.addEventListener("abort", () => reject(new Error("aborted"))));
      }
      await Promise.resolve();
      return value;
    } finally {
      api.inflight -= 1;
    }
  }
  const core = {
    listNode: (_param: unknown, options: Options) =>
      answer("nodes", options, {
        items: [{ metadata: { name: "node-1", labels: {} }, status: { conditions: [{ type: "Ready", status: "True" }], capacity: {} } }],
      }),
    listNamespacedPod: (_param: unknown, options: Options) =>
      answer("pods", options, {
        items: [{ metadata: { name: "worker-1", labels: { "app.kubernetes.io/component": "worker" } }, spec: { nodeName: "node-1" }, status: {} }],
      }),
  };
  class KubeConfig {
    currentContext = "test-context";
    loadFromDefault() {
      api.calls.push("config");
    }
    makeApiClient() {
      return core;
    }
  }
  return { KubeConfig, CoreV1Api: class {} };
});

const plane = () => new KubernetesRuntime(tmpdir(), tmpdir(), false);

describe("the live cluster snapshot", () => {
  afterEach(() => {
    vi.useRealTimers();
    api.calls = [];
    api.signals = [];
    api.most = 0;
    api.hang = false;
  });

  it("reads nodes and pods once, side by side, for every viewer polling together", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date"] });
    const snapshots = await Promise.all([1, 2, 3, 4, 5].map(() => Effect.runPromise(plane().cluster("ns-shared"))));
    expect(api.calls.sort()).toEqual(["config", "nodes", "pods"]);
    expect(api.most).toBe(2);
    expect(snapshots[4]).toMatchObject({ context: "test-context", nodesReady: 1, nodes: [{ name: "node-1", workerCount: 1 }] });
    // The deadline does not outlive the reading.
    expect(vi.getTimerCount()).toBe(0);

    vi.setSystemTime(Date.now() + 8_000);
    await Effect.runPromise(plane().cluster("ns-shared"));
    // A later poll reads again, with the same client.
    expect(api.calls.sort()).toEqual(["config", "nodes", "nodes", "pods", "pods"]);
  });

  it("abandons a slow API server at the deadline and aborts its requests", async () => {
    vi.useFakeTimers({ toFake: ["setTimeout", "clearTimeout", "Date"] });
    api.hang = true;
    const reading = Effect.runPromise(plane().cluster("ns-slow"));
    await vi.advanceTimersByTimeAsync(4_000);
    expect(await reading).toMatchObject({ context: "unavailable", warnings: ["Timed out waiting for the Kubernetes API"] });
    expect(api.signals.map((signal) => signal.aborted)).toEqual([true, true]);
    expect(vi.getTimerCount()).toBe(0);
  });
});

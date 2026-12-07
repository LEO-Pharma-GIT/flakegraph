"use client";

import { MutationCache, QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { httpBatchStreamLink, httpLink, splitLink } from "@trpc/client";
import { createTRPCReact, getQueryKey } from "@trpc/react-query";
import { NuqsAdapter } from "nuqs/adapters/next/app";
import { useState, type ReactNode } from "react";
import { toast } from "sonner";
import { transformer } from "@/lib/transformer";
import type { AppRouter } from "@/server/trpc/router";
import type { RuntimeMode } from "@/server/protocol/schema";
import { Toaster } from "@/components/ui/sonner";
import { RUN_LIST_INPUT } from "@/deltas/runs";
import { applyWorkspaceChanges, type WorkspaceChanges, type WorkspaceView } from "@/deltas/workspace";
import { useQueryCacheUpdate, type QuerySnapshot } from "@/lib/use-query-cache-update";

export const trpc = createTRPCReact<AppRouter>();

/** The console reads sample packs from their own query, not with every session read. */
export const CONSOLE_SESSION = { samplePacks: false } as const;

/** Who the console serves; it changes only when an identity is assumed or a setting saved. */
export function useSession() {
  return trpc.auth.session.useQuery(CONSOLE_SESSION);
}

/** The session as the console holds it. */
export type SessionView = NonNullable<ReturnType<typeof useSession>["data"]>;

/** The exact cache keys mutations reconcile. */
export const queryKeys = {
  session: () => getQueryKey(trpc.auth.session, CONSOLE_SESSION, "query"),
  workspace: () => getQueryKey(trpc.workspace.get, undefined, "query"),
  runList: () => getQueryKey(trpc.runs.list, RUN_LIST_INPUT, "query"),
  run: (runId: string) => getQueryKey(trpc.runs.get, { runId }, "query"),
  documents: (runId: string) => getQueryKey(trpc.runs.documents, { runId }, "query"),
  graphAccess: (graphId: string) => getQueryKey(trpc.graphs.access, { graphId }, "query"),
  /** Every run's runs.get, for a change to a graph several runs belong to. */
  runs: () => getQueryKey(trpc.runs.get),
};

/** The workspace.get cache, for a mutation to capture before it is sent and merge its answer into. */
export function useWorkspaceCache() {
  const cache = useQueryCacheUpdate<WorkspaceView>(queryKeys.workspace());
  return {
    ...cache,
    apply: (changes: WorkspaceChanges, revision: QuerySnapshot) =>
      void cache.updateCache((current) => applyWorkspaceChanges(current, changes), revision),
  };
}

/**
 * How long an answer stays fresh before a new observer reads it again. The
 * session and fleet profile change only through actions the console
 * reconciles itself; the workspace is kept current by each mutation's
 * answer. The session and workspace are read again when the tab regains
 * focus, so a change made in another tab shows on return.
 */
function withFreshness(client: QueryClient): QueryClient {
  client.setQueryDefaults(getQueryKey(trpc.auth.session), { staleTime: 30_000, refetchOnWindowFocus: true });
  client.setQueryDefaults(getQueryKey(trpc.auth.samplePacks), { staleTime: Infinity });
  client.setQueryDefaults(getQueryKey(trpc.fleet.profile), { staleTime: Infinity });
  client.setQueryDefaults(getQueryKey(trpc.workspace.get), { staleTime: 30_000, refetchOnWindowFocus: true });
  return client;
}

// The runtime travels as a header only when the address names one; otherwise
// the server's configured default applies, which on a deployed control plane
// is the fleet it fronts.
export function getRuntimeHeader(): RuntimeMode | null {
  if (typeof window === "undefined") {
    return null;
  }
  const params = new URLSearchParams(window.location.search);
  const runtime = params.get("runtime");
  if (runtime === "kubernetes" || runtime === "snowflake" || runtime === "local") {
    return runtime;
  }
  return null;
}

/** Answers that asking again cannot change: the request itself was refused. */
const REFUSALS = new Set(["BAD_REQUEST", "UNAUTHORIZED", "FORBIDDEN", "NOT_FOUND"]);

/**
 * One more attempt for a failure that may pass, none for a refusal. A retry
 * waits for the window to have focus, so retrying a refusal would leave a
 * page in a background tab pending instead of saying why it was refused.
 */
export function shouldRetry(failureCount: number, error: unknown): boolean {
  const code = (error as { data?: { code?: unknown } } | null)?.data?.code;
  return failureCount < 1 && !(typeof code === "string" && REFUSALS.has(code));
}

const linkOptions = {
  url: "/api/trpc",
  transformer,
  headers() {
    const runtime = getRuntimeHeader();
    return runtime ? { "x-flakegraph-runtime": runtime } : {};
  },
  // While the control plane restarts, the edge answers in prose
  // ("no available server"); the parse error that follows says
  // nothing to anyone. Name the outage instead.
  fetch: async (input: RequestInfo | URL | string, init?: RequestInit) => {
    const response = await fetch(input, init);
    const type = response.headers.get("content-type") ?? "";
    if (!response.ok && !type.includes("json")) {
      const text = (await response.text()).trim().slice(0, 120);
      throw new Error(
        response.status >= 500
          ? `The control plane is not answering (${response.status}${text ? `: ${text}` : ""}). It may be restarting; try again in a moment.`
          : `The control plane refused the request (${response.status}${text ? `: ${text}` : ""}).`,
      );
    }
    return response;
  },
};

export function AppProviders({ children }: { children: ReactNode }) {
  const [queryClient] = useState(() =>
    withFreshness(
      new QueryClient({
        // Every failed action says so. A mutation that handles its own
        // failure keeps its wording; one that does not is never silent.
        mutationCache: new MutationCache({
          onError: (error, _variables, _context, mutation) => {
            if (!mutation.options.onError) {
              toast.error(error instanceof Error ? error.message : "The action failed");
            }
          },
        }),
        defaultOptions: {
          queries: { refetchOnWindowFocus: false, retry: shouldRetry },
        },
      }),
    ),
  );
  const [client] = useState(() =>
    trpc.createClient({
      links: [
        // A whole graph travels alone. Everything else shares one request per
        // tick, and each answer streams back as soon as it is ready, so a fast
        // query is not held behind the slowest one in its batch.
        splitLink({
          condition: (operation) => operation.path === "graphs.loadRun",
          true: httpLink(linkOptions),
          false: httpBatchStreamLink(linkOptions),
        }),
      ],
    }),
  );
  return (
    <trpc.Provider client={client} queryClient={queryClient}>
      <QueryClientProvider client={queryClient}>
        <NuqsAdapter>
          {children}
          <Toaster />
        </NuqsAdapter>
      </QueryClientProvider>
    </trpc.Provider>
  );
}

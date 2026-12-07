import type { RunSummaryRows } from "./db/client";
import { DISTRIBUTED_STAGE_ORDER, type RunSnapshot, type StageProgress } from "./protocol/schema";

const STALLED_AFTER_SECONDS = 300;
const TERMINAL_RUN_STATUSES = new Set(["succeeded", "failed", "cancelled"]);

/** What a run's status is judged against: the reading configuration's digest and lease. */
export interface StatusSettings {
  config_digest: string;
  lease_seconds: number;
}

/**
 * A run's summary as `flakegraph distributed status` prints it: pydantic's
 * JSON of the store's RunSummary, every timestamp in ISO 8601. Heartbeats
 * update task rows rather than the run row, so the run was last active at the
 * latest of both.
 */
export function runSummaryFromRows({ run, counts, fleet, failedDocuments, resolved }: RunSummaryRows): Record<string, unknown> {
  const updatedAt = [run.updated_at, ...counts.map((row) => row.updated_at)]
    .map(instant)
    .filter((value): value is Date => value !== null)
    .reduce((latest, value) => (value > latest ? value : latest));
  const taskCounts = counts.map((row) => ({
    stage: String(row.stage),
    status: String(row.status),
    count: Number(row.task_count),
    ready: Number(row.ready_count),
    started_at: isoOrNull(row.started_at),
    completed_at: isoOrNull(row.completed_at),
    progress: taskProgress(row.progress_json),
  }));
  return {
    run: {
      id: String(run.id),
      graph_id: String(run.graph_id),
      config: run.config_json,
      config_digest: String(run.config_digest),
      status: String(run.status),
      priority_band: String(run.priority_band),
    },
    task_counts: taskCounts,
    total_tasks: taskCounts.reduce((sum, item) => sum + item.count, 0),
    created_at: isoOrNull(run.created_at),
    updated_at: updatedAt.toISOString(),
    error: run.error_json ?? null,
    documents_failed: failedDocuments,
    fleet_config_digests: Object.fromEntries(fleet.map((row) => [String(row.stage), String(row.config_digest)])),
    resolved_failures: resolved.map((row) => ({
      task_id: String(row.task_id),
      stage: String(row.stage),
      scope_id: String(row.scope_id),
      attempts: Number(row.attempts),
      error: row.error_json ?? null,
      failed_at: isoOrNull(row.failed_at),
      retried_at: isoOrNull(row.retried_at),
    })),
    resolved_failure_count: resolved.length ? Number(resolved[0]!.total) : 0,
  };
}

/**
 * Add the diagnostics `distributed status` derives from a run's summary: the
 * same warnings, verdict and figures as `run_status_payload` in the
 * pipeline's distributed_diagnostics module, which this mirrors line by line.
 */
export function runStatusPayload(
  summary: Record<string, unknown>,
  settings: StatusSettings,
  now: Date = new Date(),
): Record<string, unknown> {
  const run = asRecord(summary.run);
  const runDigest = String(run.config_digest ?? "");
  const terminal = TERMINAL_RUN_STATUSES.has(String(run.status));
  const counts = Array.isArray(summary.task_counts) ? summary.task_counts.map(asRecord) : [];
  const fleet = asRecord(summary.fleet_config_digests) as Record<string, string>;
  const secondsSinceUpdate = Math.max(0, (now.getTime() - Date.parse(String(summary.updated_at))) / 1000);
  const digestMatches = settings.config_digest === runDigest;
  const total = (status: string) => counts.filter((item) => item.status === status).reduce((sum, item) => sum + Number(item.count), 0);
  const queuedTasks = total("queued");
  const runningTasks = total("running");
  const warnings: Array<Record<string, string>> = [];

  if (!digestMatches && !terminal) {
    warnings.push({
      code: "CONFIG_DIGEST_MISMATCH",
      message: "This configuration cannot claim tasks from the run.",
      remediation:
        "Use the run's provider, model, ontology, prompt, and graph settings, " +
        "then confirm worker_ready reports the run config_digest.",
    });
  }
  // Workers at another digest never claim this run's remaining tasks.
  const openStages = new Set(
    counts
      .filter((item) => (item.status === "queued" || item.status === "running") && Number(item.count))
      .map((item) => String(item.stage)),
  );
  const leftBehind = Object.entries(fleet)
    .filter(([stage, digest]) => openStages.has(stage) && digest !== runDigest)
    .map(([stage]) => stage)
    .sort();
  if (leftBehind.length && !terminal) {
    const served = [...new Set(leftBehind.map((stage) => fleet[stage]!.slice(0, 12)))].sort();
    warnings.push({
      code: "FLEET_DIGEST_MISMATCH",
      message:
        `The workers serving ${leftBehind.join(", ")} run configuration ` +
        `${served.join(", ")}, and this run ${runDigest.slice(0, 12)}; ` +
        "no worker will claim its remaining tasks.",
      remediation:
        "Deploy one release to every worker pool and to the client that submits " +
        "runs; then retry the run, or cancel it and resubmit it from that client.",
    });
  }
  if (!terminal && queuedTasks > 0 && runningTasks === 0 && secondsSinceUpdate >= STALLED_AFTER_SECONDS) {
    warnings.push({
      code: "QUEUED_WORK_NOT_ADVANCING",
      message: `${queuedTasks} tasks have remained queued without run activity for ${Math.trunc(secondsSinceUpdate)} seconds.`,
      remediation:
        "A worker only claims tasks whose run config_digest equals its own, so " +
        `first confirm one is running this run's ${runDigest}: it is ` +
        "reported in each worker's worker_ready log line at startup. Workers that " +
        "are healthy but report a different digest will never claim this run. " +
        "Otherwise eligible workers are busy or unhealthy; completed work is " +
        "durable and the run resumes when capacity returns.",
    });
  }
  const runningStalledAfter = Math.max(STALLED_AFTER_SECONDS, settings.lease_seconds / 2);
  if (!terminal && runningTasks > 0 && secondsSinceUpdate >= runningStalledAfter) {
    warnings.push({
      code: "ACTIVE_WORK_NOT_ADVANCING",
      message:
        `${runningTasks} running tasks have not reported progress or a heartbeat ` +
        `for ${Math.trunc(secondsSinceUpdate)} seconds.`,
      remediation:
        "Check worker and node health. The durable lease is reclaimed automatically " +
        "after it expires; completed prerequisites are not repeated.",
    });
  }
  const state = terminal ? "terminal" : warnings.length ? "attention_required" : runningTasks > 0 ? "processing" : "waiting";
  return {
    ...summary,
    diagnostics: {
      state,
      config_digest: { run: runDigest, local: settings.config_digest, matches: digestMatches },
      queued_tasks: queuedTasks,
      running_tasks: runningTasks,
      seconds_since_update: Math.round(secondsSinceUpdate * 1000) / 1000,
      warnings,
    },
  };
}

/**
 * Translate the CLI's bounded run diagnostics into the console's run model.
 *
 * `flakegraph distributed status` reports durable task aggregates per stage
 * and status, the run's own row, and the diagnostics the coordinator derives
 * from them. Nothing here needs a worker registry or a task scan.
 */
export function snapshotFromStatus(
  payload: Record<string, unknown>,
  base: RunSnapshot,
  now: Date = new Date(),
): RunSnapshot {
  const run = asRecord(payload.run);
  const counts = Array.isArray(payload.task_counts) ? payload.task_counts.map(asRecord) : [];
  const diagnostics = asRecord(payload.diagnostics);
  const warnings = Array.isArray(diagnostics.warnings) ? diagnostics.warnings.map(diagnosticWarning) : [];
  const documents = documentCounts(counts);
  // Documents recorded as unreadable: their prepare tasks succeeded, so the
  // task counts above cannot see them.
  const unreadable = Number(payload.documents_failed ?? 0);
  return {
    ...base,
    runId: String(run.id ?? base.runId),
    graphId: String(run.graph_id ?? base.graphId),
    status: String(run.status ?? base.status),
    startedAt: optionalString(payload.created_at) ?? base.startedAt,
    updatedAt: optionalString(payload.updated_at) ?? base.updatedAt,
    stages: stageProgress(counts, now),
    documentsTotal: documents.total,
    documentsCompleted: documents.completed,
    documentsFailed: documents.failed + (Number.isFinite(unreadable) ? unreadable : 0),
    warnings,
    error: errorMessage(payload.error) ?? base.error,
    raw: { ...base.raw, ...payload },
  };
}

/** One status row per pipeline stage, in pipeline order. */
export function stageProgress(counts: Record<string, unknown>[], now: Date = new Date()): StageProgress[] {
  const grouped = new Map<string, Map<string, number>>();
  const progressByStage = new Map<string, Record<string, unknown>>();
  const started = new Map<string, number[]>();
  const completed = new Map<string, number[]>();
  for (const item of counts) {
    const stage = String(item.stage ?? "unknown");
    const status = String(item.status ?? "unknown");
    const statuses = grouped.get(stage) ?? new Map<string, number>();
    statuses.set(status, Number(item.count ?? 0));
    grouped.set(stage, statuses);
    if (item.progress && typeof item.progress === "object") {
      progressByStage.set(stage, item.progress as Record<string, unknown>);
    }
    const startedAt = timestamp(item.started_at);
    if (startedAt !== null) {
      started.set(stage, [...(started.get(stage) ?? []), startedAt]);
    }
    const completedAt = timestamp(item.completed_at);
    if (completedAt !== null) {
      completed.set(stage, [...(completed.get(stage) ?? []), completedAt]);
    }
  }
  const stages: StageProgress[] = [];
  for (const [stage, statuses] of grouped) {
    const total = [...statuses.values()].reduce((sum, count) => sum + count, 0);
    const succeeded = statuses.get("succeeded") ?? 0;
    const state = statuses.get("failed")
      ? "failed"
      : statuses.get("running")
        ? "running"
        : total === succeeded
          ? "completed"
          : "queued";
    const stageStarted = started.has(stage) ? Math.min(...(started.get(stage) ?? [])) : null;
    const stageCompleted = completed.has(stage) ? Math.max(...(completed.get(stage) ?? [])) : null;
    const end = state === "running" ? now.getTime() : stageCompleted;
    const elapsedMs = stageStarted !== null && end !== null ? Math.max(0, Math.round(end - stageStarted)) : 0;
    let displayedCompleted = succeeded;
    let displayedTotal: number | null = total;
    let message: string | null = null;
    const progress = progressByStage.get(stage);
    if (state === "running" && progress) {
      // A single long task reports the phase it is in; the row shows phases.
      const phaseIndex = Math.max(1, Number(progress.phase_index ?? 1));
      const phaseTotal = Math.max(phaseIndex, Number(progress.phase_total ?? phaseIndex));
      const innerCompleted = Number(progress.completed ?? 0);
      const innerTotal = Number(progress.total ?? 0);
      const phaseFinished = innerTotal > 0 && innerCompleted >= innerTotal;
      displayedCompleted = Math.min(phaseTotal, phaseIndex - 1 + (phaseFinished ? 1 : 0));
      displayedTotal = phaseTotal;
      message = String(progress.message ?? "") || null;
      if (message && innerTotal > 1) {
        message = `${message} · ${innerCompleted}/${innerTotal}`;
      }
    }
    stages.push({ stage, status: state, completed: displayedCompleted, total: displayedTotal, elapsedMs, message });
  }
  const order = new Map<string, number>(DISTRIBUTED_STAGE_ORDER.map((stage, index) => [stage, index]));
  return stages.sort(
    (left, right) => (order.get(left.stage) ?? order.size) - (order.get(right.stage) ?? order.size),
  );
}

/**
 * Corpus-level counters from the per-document stages: every discovered
 * document owns one prepare task, and every document a revision revalidates
 * one task that starts its revalidation, so those stages are the total; a
 * document is complete once its compaction or its revalidation succeeds. A
 * run planned before revalidation ran window by window started each
 * revalidated document with its revalidate_document task, which also
 * finishes it. A document a revision re-extracts owns neither, so it counts
 * once it completes.
 */
export function documentCounts(counts: Record<string, unknown>[]): {
  total: number | null;
  completed: number;
  failed: number;
} {
  const count = (stage: string, status?: string) =>
    counts
      .filter((item) => item.stage === stage && (status === undefined || item.status === status))
      .reduce((sum, item) => sum + Number(item.count ?? 0), 0);
  const total =
    count("prepare_document") + Math.max(count("revalidate_document_context"), count("revalidate_document"));
  return {
    total: total || null,
    completed: count("compact_document", "succeeded") + count("revalidate_document", "succeeded"),
    failed:
      count("prepare_document", "failed") +
      count("compact_document", "failed") +
      count("revalidate_document_context", "failed") +
      count("revalidate_document", "failed"),
  };
}

/** One operator-facing sentence for a redacted run failure. */
export function errorMessage(value: unknown): string | null {
  if (value === null || value === undefined) {
    return null;
  }
  if (typeof value !== "object") {
    const text = String(value).trim();
    return text || null;
  }
  const record = value as Record<string, unknown>;
  const errorType = String(record.error_type ?? record.type ?? "Run failure");
  const message = errorSummary(String(record.error_message ?? record.message ?? ""));
  const taskId = String(record.task_id ?? record.publication_id ?? "").trim();
  const context = taskId ? `Task ${taskId}` : "Distributed run";
  return message ? `${context} failed with ${errorType}: ${message}` : `${context} failed with ${errorType}.`;
}

// Java and remote-provider exceptions stringify as a short wrapper, a useful
// server "Message:", and hundreds of stack frames; lead with the cause.
function errorSummary(message: string, limit = 500): string {
  const lines = message
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter(Boolean);
  if (lines.length === 0) {
    return "";
  }
  const flattened = lines.join(" ");
  const server = /\bMessage:\s*(.+?)(?=\s+Received status:|\s+at\s+[\w.$]+\(|$)/.exec(flattened);
  const summary = (server ? server[1] : lines[0]).trim();
  return summary.length <= limit ? summary : `${summary.slice(0, limit - 1).trimEnd()}…`;
}

function diagnosticWarning(value: unknown): string {
  if (!value || typeof value !== "object") {
    return String(value);
  }
  const record = value as Record<string, unknown>;
  const message = String(record.message ?? JSON.stringify(value));
  const remediation = String(record.remediation ?? "").trim();
  return remediation ? `${message} ${remediation}` : message;
}

function timestamp(value: unknown): number | null {
  if (!value) {
    return null;
  }
  const parsed = Date.parse(String(value));
  return Number.isNaN(parsed) ? null : parsed;
}

/** A stage's live progress as the CLI's TaskProgress model keeps it: its own fields, defaults filled. */
function taskProgress(value: unknown): Record<string, unknown> | null {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    return null;
  }
  const progress = value as Record<string, unknown>;
  return {
    phase: String(progress.phase ?? "").trim(),
    phase_index: Number(progress.phase_index),
    phase_total: Number(progress.phase_total),
    completed: Number(progress.completed ?? 0),
    total: progress.total ?? null,
    message: progress.message ?? null,
  };
}

/** A timestamp from a raw query, which arrives as PostgreSQL's text ("2026-01-01 10:00:00.123456+01"). */
function instant(value: unknown): Date | null {
  if (value === null || value === undefined) {
    return null;
  }
  const date =
    value instanceof Date ? value : new Date(String(value).replace(" ", "T").replace(/([+-]\d\d)$/, "$1:00"));
  return Number.isNaN(date.getTime()) ? null : date;
}

function isoOrNull(value: unknown): string | null {
  return instant(value)?.toISOString() ?? null;
}

function optionalString(value: unknown): string | null {
  return value ? String(value) : null;
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : {};
}

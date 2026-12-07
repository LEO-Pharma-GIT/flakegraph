import { stat } from "node:fs/promises";
import { lastJsonObject, runFlakegraph } from "./cli";
import { createDrizzle, runSummaryRows } from "./db/client";
import { runStatusPayload, runSummaryFromRows, type StatusSettings } from "./fleet-status";

/** How long one reading of a run's status serves every viewer polling it. */
const STATUS_CACHE_MS = 2_000;

const statuses = new Map<string, { at: number; value: Promise<Record<string, unknown> | null> }>();
const settingsByConfig = new Map<string, Promise<StatusSettings | null>>();

/**
 * What `flakegraph distributed status` prints for a run, or null where it
 * would fail: the run is unknown, or the store or the configuration cannot be
 * read.
 *
 * The store is read here rather than through the CLI, which cost a Python
 * start per poll. Only the configuration's digest and lease come from the CLI,
 * once per configuration file. Without a store of its own the console still
 * asks the CLI, which may find one through the configuration.
 */
export function fleetRunStatus(
  runId: string,
  configPath: string | null | undefined,
  repositoryRoot: string,
): Promise<Record<string, unknown> | null> {
  const key = `${runId}\n${configPath ?? ""}`;
  const hit = statuses.get(key);
  if (hit && Date.now() - hit.at < STATUS_CACHE_MS) {
    return hit.value;
  }
  // Never rejects, so a failed reading is shared as briefly as a good one.
  const entry = { at: Number.POSITIVE_INFINITY, value: readStatus(runId, configPath, repositoryRoot) };
  statuses.set(key, entry);
  void entry.value.then(() => {
    entry.at = Date.now();
    for (const [other, { at }] of statuses) {
      if (Date.now() - at >= STATUS_CACHE_MS) {
        statuses.delete(other);
      }
    }
  });
  return entry.value;
}

async function readStatus(
  runId: string,
  configPath: string | null | undefined,
  repositoryRoot: string,
): Promise<Record<string, unknown> | null> {
  if (!createDrizzle()) {
    const args = ["distributed", "status", "--run-id", runId, ...(configPath ? ["--config", configPath] : [])];
    return lastJsonObject((await runFlakegraph(args, { cwd: repositoryRoot })).stdout);
  }
  try {
    const [rows, settings] = await Promise.all([runSummaryRows(runId), statusSettings(configPath, repositoryRoot)]);
    return rows && settings ? runStatusPayload(runSummaryFromRows(rows), settings) : null;
  } catch (error) {
    console.warn(`Reading the status of fleet run ${runId} failed: ${error instanceof Error ? error.message : String(error)}`);
    return null;
  }
}

/** The digest and lease a configuration judges runs by, asked of the CLI once per version of the file. */
async function statusSettings(configPath: string | null | undefined, repositoryRoot: string): Promise<StatusSettings | null> {
  const modified = configPath ? await stat(configPath).then((info) => info.mtimeMs, () => null) : 0;
  if (modified === null) {
    return null;
  }
  const key = `${configPath ?? ""}\n${modified}`;
  let settings = settingsByConfig.get(key);
  if (!settings) {
    settings = (async () => {
      const args = ["distributed", "digest", ...(configPath ? ["--config", configPath] : [])];
      const payload = lastJsonObject((await runFlakegraph(args, { cwd: repositoryRoot })).stdout);
      const digest = payload?.config_digest;
      const lease = Number(payload?.lease_seconds);
      return typeof digest === "string" && digest && Number.isFinite(lease) ? { config_digest: digest, lease_seconds: lease } : null;
    })();
    settingsByConfig.set(key, settings);
    // A failure is asked again next time rather than remembered.
    void settings.then((value) => {
      if (!value && settingsByConfig.get(key) === settings) {
        settingsByConfig.delete(key);
      }
    });
  }
  return settings;
}

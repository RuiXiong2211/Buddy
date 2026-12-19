import type { CheckTopicResponse, ModelsStatus, SystemHealth } from "../../api";
import type { MicPermissionState } from "../../audio/capture";

export type Tone = "ok" | "warn" | "bad";

export const CHECKING_TOPIC = "Checking the topic…";
export const REPEATED_TOPIC = "You already did this topic. Pick a different one.";

export interface Readiness {
  modelsState: string | undefined;
  analysisRunning: boolean;
  modelsReady: boolean;
  ready: boolean;
}

export function computeReadiness(health: SystemHealth, status: ModelsStatus | null): Readiness {
  const modelsState = status?.state ?? health.modelsState;
  const analysisRunning =
    status?.busy_reason === "analysis_running" ||
    health.busyReason === "analysis_running" ||
    health.reason === "analyzing_diagram";
  const healthReady = health.modelsReady !== false;
  const modelsReady =
    modelsState === undefined
      ? healthReady
      : modelsState === "loaded" && !analysisRunning && healthReady;
  const ready = !health.lowPowerMode && health.databaseRunning && modelsReady;
  return { modelsState, analysisRunning, modelsReady, ready };
}

const MODELS_STATE_LABELS: Record<string, string> = {
  unloaded: "Models unloaded",
  loading: "Loading models",
  unloading: "Unloading",
};

function notReadyBadge(r: Readiness, health: SystemHealth): { tone: Tone; label: string } {
  if (health.lowPowerMode || !health.databaseRunning) {
    return { tone: "bad", label: "Needs attention" };
  }
  if (r.analysisRunning) return { tone: "warn", label: "Image analysis running" };
  const label = (r.modelsState && MODELS_STATE_LABELS[r.modelsState]) ?? "Starting up";
  return { tone: "warn", label };
}

export function readinessSummary(
  r: Readiness,
  health: SystemHealth,
  mic: MicPermissionState,
): { tone: Tone; label: string } {
  if (!r.ready) return notReadyBadge(r, health);
  if (mic === "denied") return { tone: "bad", label: "Mic blocked" };
  if (mic === "granted") return { tone: "ok", label: "Ready · models loaded · mic OK" };
  return { tone: "ok", label: "Ready · models loaded · mic not checked" };
}

const MODELS_STATE_BLOCKS: Record<string, string> = {
  unloaded: "Models are unloaded. Load models to start a session.",
  loading: "Models are loading.",
  unloading: "Models are unloading.",
};

export function startBlockReason(
  r: Readiness,
  health: SystemHealth,
  mic: MicPermissionState,
  topicCheck: CheckTopicResponse,
  checkingTopic: boolean,
): string | null {
  if (!health.databaseRunning) return "Local server is not reachable";
  if (r.analysisRunning) return "Image analysis is running. Models will reload automatically.";
  const stateBlock = r.modelsState && MODELS_STATE_BLOCKS[r.modelsState];
  if (stateBlock) return stateBlock;
  if (!r.modelsReady) return "Models are not ready yet.";
  if (mic === "denied") return "Microphone is blocked. Allow it in your browser settings.";
  if (!topicCheck.ok) return REPEATED_TOPIC;
  if (checkingTopic) return CHECKING_TOPIC;
  return null;
}

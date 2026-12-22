import {
  ModelsApiError,
  type Scorecard,
  type ScorecardAxisId,
  type SystemDesignDetail,
  type VoiceAgentApi,
} from "../api";
import { useModels } from "../hooks/useModelsStatus";
import { isJobActive, useSessionJob } from "../hooks/useSessionJob";
import { errorMessage } from "../utils/errors";

export const AXIS_LABELS: Record<ScorecardAxisId, string> = {
  requirements: "Requirements clarity",
  capacity: "Capacity and estimates",
  api_data: "API and data model",
  scaling: "Scaling and reliability",
  tradeoffs: "Tradeoffs and bottlenecks",
  communication: "Communication and structure",
};

export function isScorecardActive(scorecard?: Scorecard): boolean {
  return isJobActive(scorecard);
}

function needsModels(err: unknown): boolean {
  return err instanceof ModelsApiError && err.code === "models_unloaded";
}

function retryMessage(err: unknown): string | null {
  if (!err) return null;
  if (needsModels(err)) return "Models are unloaded. Load them to retry scoring.";
  return errorMessage(err, "Could not retry scorecard.");
}

export function useScorecardPolling(
  api: VoiceAgentApi,
  sessionId: string,
  detail: SystemDesignDetail | null,
  setDetail: (updater: (prev: SystemDesignDetail | null) => SystemDesignDetail | null) => void,
) {
  const { retrying, retryFailure, handleRetry } = useSessionJob({
    api,
    sessionId,
    detail,
    expectedMode: "system_design",
    setDetail,
    job: (loaded) => loaded.scorecard,
    retry: (id) => api.retryScorecard(id),
    applyRetry: (prev, scorecard) => ({ ...prev, scorecard }),
  });
  return {
    retrying,
    retryError: retryMessage(retryFailure),
    retryNeedsModels: needsModels(retryFailure),
    handleRetry,
  };
}

export function ScorecardStatus({
  scorecard,
  onRetry,
  retrying = false,
  retryError = null,
}: {
  scorecard?: Scorecard;
  onRetry?: () => void;
  retrying?: boolean;
  retryError?: string | null;
}) {
  const models = useModels();
  const modelsState = models.status?.state;
  const status = scorecard?.status ?? "none";

  if (status === "pending" && modelsState === "unloaded") {
    return (
      <section className="card row" aria-live="polite">
        <p className="dim grow">Waiting for models. Load models to generate the scorecard.</p>
        <button
          className="btn primary"
          type="button"
          disabled={models.busy}
          onClick={() => void models.loadModels()}
        >
          Load models
        </button>
      </section>
    );
  }

  if (status === "pending" && modelsState === "loading") {
    return (
      <section className="card" aria-live="polite">
        <p className="dim">Waiting for models to finish loading…</p>
      </section>
    );
  }

  if (status === "pending" || status === "running") {
    return (
      <section className="card" aria-live="polite">
        <p className="dim">Scoring in progress, about a minute</p>
      </section>
    );
  }

  if (status === "skipped") {
    return (
      <section className="card">
        <p className="dim">{scorecard?.reason || "Too little was said to score this session"}</p>
      </section>
    );
  }

  if (status === "failed") {
    return (
      <section className="card stack" style={{ gap: 8 }} role="status">
        <div className="row">
          <p className="dim grow">
            Scorecard failed{scorecard?.error ? ` (${scorecard.error})` : ""}.
          </p>
          {onRetry &&
            (modelsState === "unloaded" ? (
              <button
                className="btn primary"
                type="button"
                disabled={models.busy}
                onClick={() => void models.loadModels()}
              >
                Load models
              </button>
            ) : (
              <button className="btn" type="button" disabled={retrying} onClick={onRetry}>
                {retrying ? "Retrying…" : "Retry"}
              </button>
            ))}
        </div>
        {retryError && (
          <p className="dim" role="alert">
            {retryError}
          </p>
        )}
      </section>
    );
  }

  return (
    <section className="card">
      <p className="dim">No scorecard yet. End the session to generate one automatically.</p>
    </section>
  );
}

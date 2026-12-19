import type { DiagramAnalysis, SessionDetail, VoiceAgentApi } from "../api";
import { useModels } from "../hooks/useModelsStatus";
import { isJobActive, useSessionJob } from "../hooks/useSessionJob";
import { errorMessage } from "../utils/errors";

export function isDiagramAnalysisActive(analysis?: DiagramAnalysis): boolean {
  return isJobActive(analysis);
}

export function useDiagramAnalysisPolling<T extends SessionDetail>(
  api: VoiceAgentApi,
  sessionId: string,
  detail: T | null,
  expectedMode: T["mode"],
  setDetail: (updater: (prev: T | null) => T | null) => void,
) {
  const { retrying, retryFailure, handleRetry } = useSessionJob({
    api,
    sessionId,
    detail,
    expectedMode,
    setDetail,
    job: (loaded) => loaded.diagramAnalysis,
    retry: (id) => api.retryDiagramAnalysis(id),
    applyRetry: (prev, diagramAnalysis) => ({ ...prev, diagramAnalysis }),
  });
  const retryError = retryFailure
    ? errorMessage(retryFailure, "Could not retry diagram analysis.")
    : null;
  return { retrying, retryError, handleRetry };
}

export function DiagramAnalysisCard({
  analysis,
  onRetry,
  retrying = false,
  retryError = null,
}: {
  analysis?: DiagramAnalysis;
  onRetry?: () => void;
  retrying?: boolean;
  retryError?: string | null;
}) {
  const models = useModels();
  const modelsState = models.status?.state;
  if (!analysis || analysis.status === "none") return null;

  if (analysis.status === "pending" && modelsState === "unloaded") {
    return (
      <section className="card row" style={{ marginTop: 16 }} aria-live="polite">
        <p className="dim grow">Waiting for models. Load models to analyse the diagram.</p>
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

  if (analysis.status === "pending" || analysis.status === "running") {
    return (
      <section className="card" style={{ marginTop: 16 }} aria-live="polite">
        <p className="dim">Diagram analysis in progress, about a minute</p>
      </section>
    );
  }

  if (analysis.status === "failed") {
    return (
      <section className="card stack" style={{ marginTop: 16, gap: 8 }} role="status">
        <div className="row">
          <p className="dim grow">Diagram analysis failed</p>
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

  if (analysis.status === "done") {
    return (
      <section className="card stack" style={{ marginTop: 16 }}>
        <h2>Diagram analysis</h2>
        <div style={{ whiteSpace: "pre-wrap" }}>{analysis.text ?? ""}</div>
      </section>
    );
  }

  return null;
}

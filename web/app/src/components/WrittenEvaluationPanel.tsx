import type { ToastmastersDetail, VoiceAgentApi, WrittenEvaluation } from "../api";
import { useModels } from "../hooks/useModelsStatus";
import { isJobActive, useSessionJob } from "../hooks/useSessionJob";
import { errorMessage } from "../utils/errors";

export function isWrittenEvalActive(evaluation?: WrittenEvaluation): boolean {
  return isJobActive(evaluation);
}

export function useWrittenEvalPolling(
  api: VoiceAgentApi,
  sessionId: string,
  detail: ToastmastersDetail | null,
  setDetail: (updater: (prev: ToastmastersDetail | null) => ToastmastersDetail | null) => void,
) {
  const { retrying, retryFailure, handleRetry } = useSessionJob({
    api,
    sessionId,
    detail,
    expectedMode: "toastmasters",
    setDetail,
    job: (loaded) => loaded.writtenEvaluation,
    retry: (id) => api.retryWrittenEvaluation(id),
    applyRetry: (prev, writtenEvaluation) => ({ ...prev, writtenEvaluation }),
  });
  const retryError = retryFailure
    ? errorMessage(retryFailure, "Could not retry written evaluation.")
    : null;
  return { retrying, retryError, handleRetry };
}

export function EvaluationStatus({
  evaluation,
  onRetry,
  retrying = false,
  retryError = null,
}: {
  evaluation?: WrittenEvaluation;
  onRetry?: () => void;
  retrying?: boolean;
  retryError?: string | null;
}) {
  const models = useModels();
  const modelsState = models.status?.state;
  const status = evaluation?.status ?? "none";

  if (status === "pending" && modelsState === "unloaded") {
    return (
      <section className="card row" aria-live="polite">
        <p className="dim grow">Waiting for models. Load models to generate the evaluation.</p>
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

  if (status === "pending" || status === "running") {
    return (
      <section className="card" aria-live="polite">
        <p className="dim">Written evaluation in progress, about a minute</p>
      </section>
    );
  }

  if (status === "skipped") {
    return (
      <section className="card">
        <p className="dim">{evaluation?.reason || "No speech was recorded to evaluate"}</p>
      </section>
    );
  }

  if (status === "failed") {
    return (
      <section className="card stack" style={{ gap: 8 }} role="status">
        <div className="row">
          <p className="dim grow">
            Written evaluation failed{evaluation?.error ? ` (${evaluation.error})` : ""}.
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
      <p className="dim">No written evaluation yet. End the session to generate one automatically.</p>
    </section>
  );
}

export function EvaluationCards({ evaluation }: { evaluation: WrittenEvaluation }) {
  const parts = [
    ["Commend", evaluation.commend_1],
    ["Recommend", evaluation.recommend],
    ["Commend", evaluation.commend_2],
  ];
  return (
    <div className="ov-crc" role="group" aria-label="Written evaluation">
      {parts.map(([title, text], idx) => (
        <section className="card" key={idx}>
          <h2>{title}</h2>
          <p>{text}</p>
        </section>
      ))}
    </div>
  );
}

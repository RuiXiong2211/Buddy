import { useCallback, useEffect, useRef, useState } from "react";
import type { ToastmastersDetail, VoiceAgentApi, WrittenEvaluation } from "../api";
import { useModels } from "../hooks/useModelsStatus";
import { SCORING_POLL_MS } from "./ScorecardPanel";

export function isWrittenEvalActive(evaluation?: WrittenEvaluation): boolean {
  return evaluation?.status === "pending" || evaluation?.status === "running";
}

export function useWrittenEvalPolling(
  api: VoiceAgentApi,
  sessionId: string,
  detail: ToastmastersDetail | null,
  setDetail: (updater: (prev: ToastmastersDetail | null) => ToastmastersDetail | null) => void,
) {
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const active = Boolean(detail && !detail.isMock && isWrittenEvalActive(detail.writtenEvaluation));

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (!active || !sessionId) return;
    let cancelled = false;
    let inFlight = false;
    const timer = window.setInterval(() => {
      if (cancelled || inFlight) return;
      inFlight = true;
      void api
        .getSession(sessionId)
        .then((loaded) => {
          if (cancelled || !mountedRef.current) return;
          if (loaded && loaded.mode === "toastmasters") {
            setDetail(() => loaded);
          }
        })
        .catch(() => {
          undefined;
        })
        .finally(() => {
          inFlight = false;
        });
    }, SCORING_POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [active, api, sessionId, setDetail]);

  const handleRetry = useCallback(() => {
    if (!sessionId || retrying) return;
    setRetrying(true);
    setRetryError(null);
    void api
      .retryWrittenEvaluation(sessionId)
      .then((nextEval) => {
        if (!mountedRef.current) return;
        setDetail((prev) => (prev ? { ...prev, writtenEvaluation: nextEval } : prev));
      })
      .catch((err) => {
        if (!mountedRef.current) return;
        setRetryError(
          err instanceof Error ? err.message : "Could not retry written evaluation.",
        );
      })
      .finally(() => {
        if (mountedRef.current) setRetrying(false);
      });
  }, [api, retrying, sessionId, setDetail]);

  return { retrying, retryError, handleRetry };
}

export function WrittenEvaluationPanel({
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
      <section className="card row" style={{ marginTop: 16 }} aria-live="polite">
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
      <section className="card" style={{ marginTop: 16 }} aria-live="polite">
        <p className="dim">Written evaluation in progress, about a minute</p>
      </section>
    );
  }

  if (status === "skipped") {
    return (
      <section className="card" style={{ marginTop: 16 }}>
        <p className="dim">{evaluation?.reason || "No speech was recorded to evaluate"}</p>
      </section>
    );
  }

  if (status === "failed") {
    return (
      <section className="card stack" style={{ marginTop: 16, gap: 8 }} role="status">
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

  if (status !== "done") {
    return (
      <section className="card" style={{ marginTop: 16 }}>
        <p className="dim">
          No written evaluation yet. End the session to generate one automatically.
        </p>
      </section>
    );
  }

  return (
    <section className="card sum stack" style={{ marginTop: 16 }}>
      <div className="row">
        <h2>Written evaluation</h2>
        <span className="tag">Deep CRC</span>
      </div>
      <h3>Commend</h3>
      <p>{evaluation?.commend_1}</p>
      <h3>Recommend</h3>
      <p>{evaluation?.recommend}</p>
      <h3>Commend</h3>
      <p>{evaluation?.commend_2}</p>
      <h3>Summary</h3>
      <p>{evaluation?.summary}</p>
      <h3>Focus next time</h3>
      <p>{evaluation?.focus_next}</p>
    </section>
  );
}

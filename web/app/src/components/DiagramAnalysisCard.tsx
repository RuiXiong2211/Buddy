import { useCallback, useEffect, useRef, useState } from "react";
import type { DiagramAnalysis, SessionDetail, VoiceAgentApi } from "../api";
import { useModels } from "../hooks/useModelsStatus";

export const DIAGRAM_ANALYSIS_POLL_MS = 3000;

export function isDiagramAnalysisActive(analysis?: DiagramAnalysis): boolean {
  return analysis?.status === "pending" || analysis?.status === "running";
}

export function useDiagramAnalysisPolling<T extends SessionDetail>(
  api: VoiceAgentApi,
  sessionId: string,
  detail: T | null,
  expectedMode: T["mode"],
  setDetail: (updater: (prev: T | null) => T | null) => void,
) {
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const active = Boolean(
    detail && !detail.isMock && isDiagramAnalysisActive(detail.diagramAnalysis),
  );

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
          if (loaded && loaded.mode === expectedMode) {
            setDetail(() => loaded as T);
          }
        })
        .catch(() => {
          undefined;
        })
        .finally(() => {
          inFlight = false;
        });
    }, DIAGRAM_ANALYSIS_POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [active, api, expectedMode, sessionId, setDetail]);

  const handleRetry = useCallback(() => {
    if (!sessionId || retrying) return;
    setRetrying(true);
    setRetryError(null);
    void api
      .retryDiagramAnalysis(sessionId)
      .then((nextAnalysis) => {
        if (!mountedRef.current) return;
        setDetail((prev) =>
          prev
            ? {
                ...prev,
                diagramAnalysis: nextAnalysis,
              }
            : prev,
        );
      })
      .catch((err) => {
        if (!mountedRef.current) return;
        setRetryError(err instanceof Error ? err.message : "Could not retry diagram analysis.");
      })
      .finally(() => {
        if (mountedRef.current) {
          setRetrying(false);
        }
      });
  }, [api, retrying, sessionId, setDetail]);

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

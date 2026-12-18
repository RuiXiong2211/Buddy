import { useCallback, useEffect, useRef, useState } from "react";
import {
  ModelsApiError,
  type OverallBar,
  type PillTone,
  type Scorecard,
  type ScorecardAxisId,
  type SystemDesignDetail,
  type VoiceAgentApi,
} from "../api";
import { useModels } from "../hooks/useModelsStatus";

export const SCORING_POLL_MS = 3000;

export const AXIS_LABELS: Record<ScorecardAxisId, string> = {
  requirements: "Requirements clarity",
  capacity: "Capacity and estimates",
  api_data: "API and data model",
  scaling: "Scaling and reliability",
  tradeoffs: "Tradeoffs and bottlenecks",
  communication: "Communication and structure",
};

const BAR_META: Record<OverallBar, { label: string; tone: PillTone }> = {
  below: { label: "Below bar", tone: "bad" },
  borderline: { label: "Borderline", tone: "warn" },
  meets: { label: "Meets bar", tone: "ok" },
  exceeds: { label: "Exceeds", tone: "accent" },
};

export function isScorecardActive(scorecard?: Scorecard): boolean {
  return scorecard?.status === "pending" || scorecard?.status === "running";
}

export function useScorecardPolling(
  api: VoiceAgentApi,
  sessionId: string,
  detail: SystemDesignDetail | null,
  setDetail: (updater: (prev: SystemDesignDetail | null) => SystemDesignDetail | null) => void,
) {
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState<string | null>(null);
  const [retryNeedsModels, setRetryNeedsModels] = useState(false);
  const mountedRef = useRef(true);
  const active = Boolean(detail && !detail.isMock && isScorecardActive(detail.scorecard));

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
          if (loaded && loaded.mode === "system_design") {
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
    setRetryNeedsModels(false);
    void api
      .retryScorecard(sessionId)
      .then((nextScorecard) => {
        if (!mountedRef.current) return;
        setDetail((prev) => (prev ? { ...prev, scorecard: nextScorecard } : prev));
      })
      .catch((err) => {
        if (!mountedRef.current) return;
        if (err instanceof ModelsApiError && err.code === "models_unloaded") {
          setRetryNeedsModels(true);
          setRetryError("Models are unloaded. Load them to retry scoring.");
        } else {
          setRetryError(err instanceof Error ? err.message : "Could not retry scorecard.");
        }
      })
      .finally(() => {
        if (mountedRef.current) setRetrying(false);
      });
  }, [api, retrying, sessionId, setDetail]);

  return { retrying, retryError, retryNeedsModels, handleRetry };
}

export function ScorecardPanel({
  scorecard,
  onRetry,
  onSelectTurn,
  retrying = false,
  retryError = null,
}: {
  scorecard?: Scorecard;
  onRetry?: () => void;
  onSelectTurn?: (turnNumber: number) => void;
  retrying?: boolean;
  retryError?: string | null;
}) {
  const models = useModels();
  const modelsState = models.status?.state;
  const status = scorecard?.status ?? "none";

  if (status === "pending" && modelsState === "unloaded") {
    return (
      <section className="card row" style={{ marginTop: 16 }} aria-live="polite">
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
      <section className="card" style={{ marginTop: 16 }} aria-live="polite">
        <p className="dim">Waiting for models to finish loading…</p>
      </section>
    );
  }

  if (status === "pending" || status === "running") {
    return (
      <section className="card" style={{ marginTop: 16 }} aria-live="polite">
        <p className="dim">Scoring in progress, about a minute</p>
      </section>
    );
  }

  if (status === "skipped") {
    return (
      <section className="card" style={{ marginTop: 16 }}>
        <p className="dim">{scorecard?.reason || "Too little was said to score this session"}</p>
      </section>
    );
  }

  if (status === "failed") {
    return (
      <section className="card stack" style={{ marginTop: 16, gap: 8 }} role="status">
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

  if (status !== "done" || !scorecard?.axes || !scorecard?.overall) {
    return (
      <section className="card" style={{ marginTop: 16 }}>
        <p className="dim">No scorecard yet. End the session to generate one automatically.</p>
      </section>
    );
  }

  const barInfo = BAR_META[scorecard.overall.bar] ?? BAR_META.borderline;
  const overallScoreText =
    typeof scorecard.overall_score === "number"
      ? `${scorecard.overall_score.toFixed(1)} / 5`
      : "No covered axes";

  return (
    <section className="stack scorecard-panel" style={{ marginTop: 16 }}>
      <div className="card stack">
        <div className="row" style={{ gap: 10 }}>
          <h2>Overall</h2>
          <span className={`pill ${barInfo.tone}`} data-testid="overall-bar">
            {barInfo.label}
          </span>
          <span className="tag mono" data-testid="overall-score">
            {overallScoreText}
          </span>
        </div>
        <p>{scorecard.overall.summary}</p>
      </div>

      <div className="card stack">
        <h2>Six axes</h2>
        <div className="scorecard-axes">
          {scorecard.axes.map((axis) => (
            <div className="scorecard-axis" key={axis.id} data-testid={`axis-${axis.id}`}>
              <div className="scorecard-axis-head">
                <span className="scorecard-axis-name">{AXIS_LABELS[axis.id] ?? axis.id}</span>
                {axis.covered && typeof axis.score === "number" ? (
                  <span
                    className="score-dots"
                    role="img"
                    aria-label={`${axis.score} out of 5`}
                  >
                    {[1, 2, 3, 4, 5].map((n) => (
                      <i
                        key={n}
                        className={`${n <= axis.score! ? "on" : ""}${axis.score! <= 2 ? " low" : ""}`}
                      />
                    ))}
                  </span>
                ) : (
                  <span className="tag">Not covered</span>
                )}
              </div>
              <p className="scorecard-axis-summary">{axis.summary}</p>
              {axis.evidence.length > 0 && (
                <ul className="scorecard-evidence">
                  {axis.evidence.map((ev, idx) => (
                    <li key={`${ev.turn}-${idx}`}>
                      {onSelectTurn ? (
                        <button
                          type="button"
                          className="tag mono scorecard-evidence-btn"
                          onClick={() => onSelectTurn(ev.turn)}
                        >
                          Turn {ev.turn}
                        </button>
                      ) : (
                        <span className="tag mono">Turn {ev.turn}</span>
                      )}{" "}
                      <span className="scorecard-quote">“{ev.quote}”</span>
                    </li>
                  ))}
                </ul>
              )}
              {axis.evidence_unverified && (
                <p className="faint" style={{ fontSize: "0.8125rem" }}>
                  Quoted evidence could not be verified verbatim against the transcript.
                </p>
              )}
              <p className="dim scorecard-gap">
                <b>Next step:</b> {axis.gap}
              </p>
            </div>
          ))}
        </div>
      </div>

      {Array.isArray(scorecard.drills) && scorecard.drills.length > 0 && (
        <div className="card stack">
          <h2>Three drills for next time</h2>
          <div className="scorecard-drills">
            {scorecard.drills.map((drill, idx) => (
              <article className="scorecard-drill" key={`${drill.axis}-${idx}`}>
                <div className="row" style={{ gap: 8 }}>
                  <h3>{drill.title}</h3>
                  <span className="tag">{AXIS_LABELS[drill.axis] ?? drill.axis}</span>
                  <span className="tag mono">{drill.minutes} min</span>
                </div>
                <p>{drill.task}</p>
                <p className="dim" style={{ fontSize: "0.875rem" }}>
                  <b>Success check:</b> {drill.success}
                </p>
              </article>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}

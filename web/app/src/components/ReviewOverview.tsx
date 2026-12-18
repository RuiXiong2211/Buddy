import { useEffect, useState } from "react";
import {
  useApi,
  type OverallBar,
  type Scorecard,
  type ScorecardAxisItem,
  type SystemDesignDetail,
  type VoiceAgentApi,
} from "../api";
import { formatClock } from "../utils/format";
import { AXIS_LABELS, ScorecardPanel } from "./ScorecardPanel";
import "../styles/review.css";

const BAR_LABELS: Record<OverallBar, string> = {
  below: "Below bar",
  borderline: "Borderline",
  meets: "Meets bar",
  exceeds: "Exceeds",
};

const PREVIOUS_LOOKBACK = 3;

export function scoredAxes(scorecard?: Scorecard): ScorecardAxisItem[] | null {
  if (scorecard?.status !== "done" || !scorecard.axes?.length) return null;
  return scorecard.axes;
}

function numericScore(axis?: ScorecardAxisItem): number | null {
  if (!axis?.covered || typeof axis.score !== "number") return null;
  return axis.score;
}

export function axisDelta(
  current?: ScorecardAxisItem,
  previous?: ScorecardAxisItem[] | null,
): number | null {
  if (!previous) return null;
  const now = numericScore(current);
  const before = numericScore(previous.find((axis) => axis.id === current?.id));
  if (now === null || before === null) return null;
  return now - before;
}

export function deltaText(delta: number): string {
  if (delta > 0) return `▲ ${delta} vs last`;
  if (delta < 0) return `▼ ${Math.abs(delta)} vs last`;
  return "± 0 vs last";
}

export interface PreviousScores {
  axes: ScorecardAxisItem[] | null;
  note: string | null;
}

const LOADING: PreviousScores = { axes: null, note: null };

export function usePreviousAxes(
  api: VoiceAgentApi,
  detail: SystemDesignDetail,
  enabled: boolean,
): PreviousScores {
  const [previous, setPrevious] = useState<PreviousScores>(LOADING);
  const startedAt = detail.session.startedAt;
  const sessionId = detail.session.id;

  useEffect(() => {
    if (!enabled || !startedAt) return;
    let cancelled = false;
    setPrevious(LOADING);
    const find = async (): Promise<PreviousScores> => {
      const sessions = await api.listSessions("system_design");
      const earlier = sessions
        .filter((item) => item.id !== sessionId && item.startedAt && item.startedAt < startedAt)
        .sort((a, b) => (b.startedAt ?? "").localeCompare(a.startedAt ?? ""));
      if (earlier.length === 0) return { axes: null, note: "First scored session" };
      for (const item of earlier.slice(0, PREVIOUS_LOOKBACK)) {
        const loaded = await api.getSession(item.id);
        const axes = loaded?.mode === "system_design" ? scoredAxes(loaded.scorecard) : null;
        if (axes) return { axes, note: null };
      }
      return { axes: null, note: "No recent scored session to compare" };
    };
    find()
      .then((result) => {
        if (!cancelled) setPrevious(result);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [api, enabled, sessionId, startedAt]);

  return previous;
}

function ScoreRow({
  axis,
  previous,
  showDeltas,
}: {
  axis: ScorecardAxisItem;
  previous: ScorecardAxisItem[] | null;
  showDeltas: boolean;
}) {
  const score = numericScore(axis);
  const delta = showDeltas ? axisDelta(axis, previous) : null;
  return (
    <li className="ov-score" data-testid={`ov-axis-${axis.id}`}>
      <span className="ov-score-name">{AXIS_LABELS[axis.id] ?? axis.id}</span>
      {score === null ? (
        <>
          <span className="ov-bar ov-bar-empty" aria-hidden="true" />
          <span className="ov-score-num dim">not covered</span>
        </>
      ) : (
        <>
          <span
            className="ov-bar"
            role="img"
            aria-label={`${score} out of 5`}
            style={{ ["--pct" as string]: `${(score / 5) * 100}%` }}
          >
            <i />
          </span>
          <span className="ov-score-num mono">{score}</span>
        </>
      )}
      {delta !== null && (
        <span className="ov-delta mono" data-testid={`ov-delta-${axis.id}`}>
          {deltaText(delta)}
        </span>
      )}
    </li>
  );
}

export function ReviewOverview({
  detail,
  canSeek,
  onSeekTurn,
  onRetry,
  retrying,
  retryError,
  onSelectTurn,
}: {
  detail: SystemDesignDetail;
  canSeek: (turnNumber: number) => boolean;
  onSeekTurn: (turnNumber: number) => void;
  onRetry: () => void;
  retrying: boolean;
  retryError: string | null;
  onSelectTurn: (turnNumber: number) => void;
}) {
  const api = useApi();
  const scorecard = detail.scorecard;
  const axes = scoredAxes(scorecard);
  const previous = usePreviousAxes(api, detail, Boolean(axes));

  if (!axes || !scorecard) {
    return (
      <ScorecardPanel
        scorecard={scorecard}
        onRetry={onRetry}
        onSelectTurn={onSelectTurn}
        retrying={retrying}
        retryError={retryError}
      />
    );
  }

  const evidenceAxes = axes.filter((axis) => axis.covered && axis.evidence.length > 0);
  const drills = scorecard.drills ?? [];
  const overall = scorecard.overall;

  return (
    <section className="ov stack" data-testid="review-overview">
      <div className="card stack">
        <div className="row" style={{ gap: 10 }}>
          <h2>Scores</h2>
          {typeof scorecard.overall_score === "number" && (
            <span className="tag mono" data-testid="ov-overall-score">
              {scorecard.overall_score.toFixed(1)} / 5
            </span>
          )}
          {overall && (
            <span className="tag" data-testid="ov-overall-bar">
              {BAR_LABELS[overall.bar] ?? overall.bar}
            </span>
          )}
          {previous.note && (
            <span className="dim ov-note" data-testid="ov-first-scored">
              {previous.note}
            </span>
          )}
        </div>
        <ul className="ov-scores">
          {axes.map((axis) => (
            <ScoreRow key={axis.id} axis={axis} previous={previous.axes} showDeltas={Boolean(previous.axes)} />
          ))}
        </ul>
      </div>

      {drills.length > 0 && (
        <div className="card stack">
          <h2>Three drills for next time</h2>
          <div className="ov-drills">
            {drills.map((drill, idx) => (
              <article className="ov-drill" key={`${drill.axis}-${idx}`}>
                <div className="row" style={{ gap: 8 }}>
                  <span className="tag">{AXIS_LABELS[drill.axis] ?? drill.axis}</span>
                  <span className="tag mono">{drill.minutes} min</span>
                </div>
                <h3>{drill.title}</h3>
                <p>{drill.task}</p>
                <p className="dim ov-success">
                  <b>Success check:</b> {drill.success}
                </p>
              </article>
            ))}
          </div>
        </div>
      )}

      {evidenceAxes.length > 0 && (
        <div className="card stack">
          <h2>Evidence</h2>
          {evidenceAxes.map((axis) => (
            <div key={axis.id} className="ov-evidence">
              <h3>{AXIS_LABELS[axis.id] ?? axis.id}</h3>
              <ul>
                {axis.evidence.map((ev, idx) => {
                  const text = `“${ev.quote}”`;
                  const turn = detail.turns[ev.turn - 1];
                  return (
                    <li key={`${ev.turn}-${idx}`}>
                      {canSeek(ev.turn) ? (
                        <button
                          type="button"
                          className="ov-quote"
                          onClick={() => onSeekTurn(ev.turn)}
                        >
                          <span className="sr-only">
                            Play from {formatClock(turn?.audioStart ?? 0)}:{" "}
                          </span>
                          <span className="tag mono">Turn {ev.turn}</span> {text}
                        </button>
                      ) : (
                        <span>
                          <span className="tag mono">Turn {ev.turn}</span> {text}
                        </span>
                      )}
                    </li>
                  );
                })}
              </ul>
            </div>
          ))}
        </div>
      )}
    </section>
  );
}

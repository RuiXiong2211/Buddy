import { useEffect, useState, type ReactNode } from "react";
import {
  useApi,
  type OverallBar,
  type PillTone,
  type Scorecard,
  type ScorecardAxisItem,
  type ScorecardDrill,
  type ScorecardEvidence,
  type SystemDesignDetail,
  type VoiceAgentApi,
} from "../api";
import { formatClock } from "../utils/format";
import { isDrillTitle } from "../utils/drill";
import { changeText } from "../utils/progress";
import { DrillLink } from "./review/PractiseLinks";
import { AXIS_LABELS, ScorecardStatus } from "./ScorecardStatus";
import "../styles/review.css";

const BAR_META: Record<OverallBar, { label: string; tone: PillTone }> = {
  below: { label: "Below bar", tone: "bad" },
  borderline: { label: "Borderline", tone: "warn" },
  meets: { label: "Meets bar", tone: "ok" },
  exceeds: { label: "Exceeds", tone: "accent" },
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

export interface PreviousScores {
  axes: ScorecardAxisItem[] | null;
  overall: number | null;
  note: string | null;
}

const LOADING: PreviousScores = { axes: null, overall: null, note: null };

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
        .filter((item) => item.id !== sessionId && !isDrillTitle(item.title))
        .filter((item) => item.startedAt && item.startedAt < startedAt)
        .sort((a, b) => (b.startedAt ?? "").localeCompare(a.startedAt ?? ""));
      if (earlier.length === 0) return { axes: null, overall: null, note: "First scored session" };
      for (const item of earlier.slice(0, PREVIOUS_LOOKBACK)) {
        const loaded = await api.getSession(item.id);
        const scorecard = loaded?.mode === "system_design" ? loaded.scorecard : undefined;
        const axes = scoredAxes(scorecard);
        if (axes) return { axes, overall: scorecard?.overall_score ?? null, note: null };
      }
      return { axes: null, overall: null, note: "No recent scored session to compare" };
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

function weakestAxis(axes: ScorecardAxisItem[]): ScorecardAxisItem | undefined {
  return axes
    .filter((axis) => numericScore(axis) !== null)
    .reduce<ScorecardAxisItem | undefined>(
      (low, axis) => (!low || numericScore(axis)! < numericScore(low)! ? axis : low),
      undefined,
    );
}

interface EvidenceActions {
  canSeek: (turnNumber: number) => boolean;
  onSeekTurn: (turnNumber: number) => void;
  onSelectTurn: (turnNumber: number) => void;
}

interface EvidenceItemProps extends EvidenceActions {
  evidence: ScorecardEvidence;
  startSeconds: number;
}

function EvidenceItem({
  evidence,
  startSeconds,
  canSeek,
  onSeekTurn,
  onSelectTurn,
}: EvidenceItemProps) {
  const { turn, quote } = evidence;
  return (
    <li>
      {canSeek(turn) ? (
        <button type="button" className="ov-quote" onClick={() => onSeekTurn(turn)}>
          <span className="sr-only">Play from {formatClock(startSeconds)}: </span>“{quote}”
        </button>
      ) : (
        <span>“{quote}”</span>
      )}
      <button type="button" className="tag mono ov-turn" onClick={() => onSelectTurn(turn)}>
        Turn {turn}
      </button>
    </li>
  );
}

interface SkillRowProps extends EvidenceActions {
  axis: ScorecardAxisItem;
  previous: ScorecardAxisItem[] | null;
  startOfTurn: (turnNumber: number) => number;
  defaultOpen: boolean;
}

function SkillRow({ axis, previous, startOfTurn, defaultOpen, ...actions }: SkillRowProps) {
  const score = numericScore(axis);
  const delta = axisDelta(axis, previous);
  return (
    <details className="ov-skill" data-testid={`ov-axis-${axis.id}`} open={defaultOpen}>
      <summary className="ov-score">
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
            {changeText(delta)}
          </span>
        )}
      </summary>
      <div className="ov-skill-body">
        {axis.summary && <p>{axis.summary}</p>}
        {axis.evidence.length > 0 && (
          <ul className="ov-evidence">
            {axis.evidence.map((evidence, idx) => (
              <EvidenceItem
                key={`${evidence.turn}-${idx}`}
                evidence={evidence}
                startSeconds={startOfTurn(evidence.turn)}
                {...actions}
              />
            ))}
          </ul>
        )}
        {axis.evidence_unverified && (
          <p className="faint small">
            Quoted evidence could not be verified verbatim against the transcript.
          </p>
        )}
        {axis.gap && (
          <p>
            <b>Next step:</b> {axis.gap}
          </p>
        )}
      </div>
    </details>
  );
}

function Verdict({ scorecard, previous }: { scorecard: Scorecard; previous: PreviousScores }) {
  const { overall, overall_score: score } = scorecard;
  const bar = overall ? (BAR_META[overall.bar] ?? BAR_META.borderline) : null;
  const hasScore = typeof score === "number";
  return (
    <div className="card ov-verdict">
      <div className="ov-overall" data-testid="ov-overall-score">
        {hasScore ? score.toFixed(1) : "–"} <small>/ 5</small>
      </div>
      <div className="ov-verdict-text">
        <h2>Verdict</h2>
        <p className="ov-lead">{overall?.summary}</p>
      </div>
      <div className="ov-verdict-side">
        {bar && (
          <span className={`pill ${bar.tone}`} data-testid="ov-overall-bar">
            {bar.label}
          </span>
        )}
        {hasScore && previous.overall !== null && (
          <span className="ov-delta mono" data-testid="ov-overall-delta">
            {changeText(score - previous.overall)}
          </span>
        )}
        {previous.note && (
          <span className="dim small" data-testid="ov-first-scored">
            {previous.note}
          </span>
        )}
      </div>
    </div>
  );
}

function Drills({ drills, persona }: { drills: ScorecardDrill[]; persona?: string }) {
  return (
    <div className="card stack">
      <h2>Practise next</h2>
      {drills.map((drill, idx) => (
        <article className="ov-drill" key={`${drill.axis}-${idx}`}>
          <h3>{drill.title}</h3>
          <p>{drill.task}</p>
          <p className="dim small">
            <b>Success check:</b> {drill.success}
          </p>
          <div className="row">
            <DrillLink drill={drill} persona={persona} primary={idx === 0} />
            <span className="tag">{AXIS_LABELS[drill.axis] ?? drill.axis}</span>
          </div>
        </article>
      ))}
    </div>
  );
}

interface ReviewOverviewProps extends EvidenceActions {
  detail: SystemDesignDetail;
  player: ReactNode;
  onRetry: () => void;
  retrying: boolean;
  retryError: string | null;
}

export function ReviewOverview({
  detail,
  player,
  onRetry,
  retrying,
  retryError,
  ...actions
}: ReviewOverviewProps) {
  const api = useApi();
  const scorecard = detail.scorecard;
  const axes = scoredAxes(scorecard);
  const previous = usePreviousAxes(api, detail, Boolean(axes));

  if (!axes || !scorecard) {
    return (
      <section className="ov stack">
        <ScorecardStatus
          scorecard={scorecard}
          onRetry={onRetry}
          retrying={retrying}
          retryError={retryError}
        />
        {player}
      </section>
    );
  }

  const drills = scorecard.drills ?? [];
  const weakest = weakestAxis(axes);

  return (
    <section className="ov stack" data-testid="review-overview">
      <Verdict scorecard={scorecard} previous={previous} />
      {player}
      <div className="ov-columns">
        <div className="card stack">
          <h2>Skills</h2>
          <div>
            {axes.map((axis) => (
              <SkillRow
                key={axis.id}
                axis={axis}
                previous={previous.axes}
                startOfTurn={(n) => detail.turns[n - 1]?.audioStart ?? 0}
                defaultOpen={axis === weakest}
                {...actions}
              />
            ))}
          </div>
        </div>
        {drills.length > 0 && <Drills drills={drills} persona={detail.session.persona} />}
      </div>
    </section>
  );
}

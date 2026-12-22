import type { ScorecardAxisId } from "../api";
import { TREND_LENGTH, changeText, type ScoredInterview } from "../utils/progress";
import { AXIS_LABELS } from "./ScorecardStatus";
import "../styles/progress.css";

const MAX_SCORE = 5;
const TREND_PX_PER_POINT = 16;
const AXIS_IDS = Object.keys(AXIS_LABELS) as ScorecardAxisId[];

interface ChartProps {
  interviews: ScoredInterview[];
}

function barHeight(score: number) {
  return { height: `${(score / MAX_SCORE) * 100}%` };
}

export function OverallTrend({ interviews }: ChartProps) {
  const recent = interviews.slice(-TREND_LENGTH);
  if (recent.length < 2) return null;
  const change = recent[recent.length - 1].overall - recent[recent.length - 2].overall;
  return (
    <section className="card home-side-card" aria-labelledby="trend-h">
      <h2 id="trend-h">Last {recent.length} interviews</h2>
      <ol className="trend-bars">
        {recent.map((item) => (
          <li key={item.id} title={`${item.title}, ${item.when}`}>
            <span className="trend-value">{item.overall.toFixed(1)}</span>
            <i aria-hidden="true" style={{ height: item.overall * TREND_PX_PER_POINT }} />
          </li>
        ))}
      </ol>
      <p className="dim small">Overall score out of 5, oldest first. {changeText(change)}.</p>
    </section>
  );
}

export function SkillsTrend({ interviews }: ChartProps) {
  const recent = interviews.slice(-TREND_LENGTH);
  if (recent.length < 2) return null;
  return (
    <section className="card skills-trend" aria-labelledby="skills-h">
      <h2 id="skills-h">Skills, last {recent.length} interviews</h2>
      <dl>
        {AXIS_IDS.map((id) => {
          const scores = recent.map((item) => item.axes[id] ?? null);
          const latest = scores[scores.length - 1];
          return (
            <div className="skill-trend" key={id}>
              <dt>{AXIS_LABELS[id]}</dt>
              <dd>
                <span
                  className="skill-plot"
                  role="img"
                  aria-label={`Oldest to newest: ${scores.map((s) => s ?? "not covered").join(", ")}`}
                >
                  {scores.map((score, idx) => (
                    <span key={recent[idx].id} title={`${recent[idx].title}: ${score ?? "not covered"}`}>
                      <i
                        className={score === null ? "missing" : undefined}
                        style={score === null ? undefined : barHeight(score)}
                      />
                    </span>
                  ))}
                </span>
                <b aria-hidden="true">{latest ?? "–"}</b>
              </dd>
            </div>
          );
        })}
      </dl>
      <p className="dim small">Scores out of 5, oldest first. A grey stub means not covered.</p>
    </section>
  );
}

import type { SystemDesignDetail, ToastmastersDetail } from "../../api";
import { formatClock } from "../../utils/format";

export function ExampleScorecard({ detail }: { detail: SystemDesignDetail }) {
  return (
    <section className="stack review-section">
      <div className="card stack">
        <div className="row">
          <h2>Overall</h2>
          <span className="tag">Example data</span>
        </div>
        <div className="row">
          <span className={`pill ${detail.overallTone}`}>{detail.overallLabel}</span>
          <span className="dim">{detail.overallSummary}</span>
        </div>
        <p className="faint small">
          Written after the session ended by the same local model, with more thinking time than
          during the conversation. It is a practice signal, not a real interview result.
        </p>
      </div>

      <div className="card stack">
        <h2>Six points</h2>
        <div className="axes">
          {detail.axes.map((axis) => (
            <div className="axis" key={axis.name}>
              <span className="name">{axis.name}</span>
              <span className="score-dots" role="img" aria-label={`${axis.score} out of 5`}>
                {[1, 2, 3, 4, 5].map((n) => (
                  <i
                    key={n}
                    className={`${n <= axis.score ? "on" : ""}${axis.score <= 2 ? " low" : ""}`}
                  />
                ))}
              </span>
              <span className="why">{axis.why}</span>
            </div>
          ))}
        </div>
      </div>

      <div className="card stack">
        <h2>Three drills for next time</h2>
        <ol className="example-drills">
          {detail.drills.map((drill) => (
            <li key={drill}>{drill}</li>
          ))}
        </ol>
      </div>
    </section>
  );
}

export function ExampleWrittenEvaluation({ detail }: { detail: ToastmastersDetail }) {
  return (
    <section className="card sum review-section">
      <div className="row">
        <h2>Written evaluation</h2>
        <span className="tag">Deep write-up</span>
      </div>
      <p className="dim example-eval-intro">
        Written after the session ended, with more thinking time than the spoken version.
      </p>
      <h3>Commend</h3>
      <p>{detail.writtenEval.commend1}</p>
      <h3>Recommend</h3>
      <ul>
        {detail.writtenEval.recommendations.map((item) => (
          <li key={item}>{item}</li>
        ))}
      </ul>
      <h3>Commend</h3>
      <p>{detail.writtenEval.commend2}</p>
    </section>
  );
}

interface ExampleDeliveryReportProps {
  detail: ToastmastersDetail;
  onPlayFrom: (seconds: number) => void;
}

export function ExampleDeliveryReport({ detail, onPlayFrom }: ExampleDeliveryReportProps) {
  const maxFillerCount = Math.max(1, ...detail.fillers.map((item) => item.count));
  const tiles: Array<[string | number, string]> = [
    [detail.speechDurationLabel, "Speech length, in range"],
    [detail.overallWpm, "Words per minute"],
    [detail.articulationWpm, "Words per minute, excluding pauses"],
    [detail.fillerTotal, `Filler words, ${detail.fillerRatePerMin} a minute`],
    [detail.longPauseCount, "Long pauses, 1.5 s or more"],
  ];
  return (
    <section className="stack">
      {detail.timingSource === "vad_degraded" && (
        <div className="banner warn" role="status">
          <div className="grow">
            <b>Approximate.</b> Word timings were not usable for this speech, so pace, filler and
            pause numbers are estimated from the word count and the silences. Treat them as rough.
          </div>
        </div>
      )}

      <div className="card stack">
        <div className="row">
          <h2>Delivery</h2>
          <span className="tag">Example data</span>
          <span className="faint small push-right">Word timings from the live recognizer</span>
        </div>
        <div className="tiles">
          {tiles.map(([value, label]) => (
            <div className="tile" key={label}>
              <span className="v">{value}</span>
              <span className="l">{label}</span>
            </div>
          ))}
        </div>
      </div>

      <div className="card stack">
        <h2>Timing</h2>
        <div className="range" aria-hidden="true">
          <div
            className="win"
            style={{
              left: `${detail.timingWindowPercent.left}%`,
              width: `${detail.timingWindowPercent.width}%`,
            }}
          />
          <div className="me" style={{ left: `${detail.timingWindowPercent.marker}%` }}>
            <b>{detail.speechDurationLabel}</b>
          </div>
        </div>
        <div className="range-labels" aria-hidden="true">
          {detail.timingScaleLabels.map((item) => (
            <span key={item.text} style={{ left: `${item.left}%` }}>
              {item.text}
            </span>
          ))}
        </div>
        <p className="dim example-summary">{detail.timingSummary}</p>
      </div>

      <div className="card stack">
        <h2>Pace over time</h2>
        <PaceChart values={detail.wpmBuckets} />
        <p className="dim example-summary">{detail.paceSummary}</p>
      </div>

      <div className="card stack">
        <h2>Filler words</h2>
        <div className="bars">
          {detail.fillers.map((filler) => (
            <div className="bar" key={filler.word}>
              <span>{filler.word}</span>
              <span className="b">
                <i style={{ width: `${(filler.count / maxFillerCount) * 100}%` }} />
              </span>
              <span className="mono">{filler.count}</span>
            </div>
          ))}
        </div>
        <p className="faint small">
          Counts come from the final transcript. They have not been checked against a
          hand-labelled recording.
        </p>
      </div>

      <div className="card stack">
        <h2>Pauses</h2>
        <div className="scroll-x">
          <table>
            <thead>
              <tr>
                <th>At</th>
                <th>Length</th>
                <th>Kind</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {detail.pauses.map((pause) => (
                <tr key={pause.atSeconds}>
                  <td className="mono">{formatClock(pause.atSeconds)}</td>
                  <td className="mono">{pause.lengthSeconds.toFixed(1)} s</td>
                  <td>
                    <span className={pause.kind === "long" ? "pill warn" : "pill plain"}>
                      {pause.kind === "long" ? "Long pause" : "Hesitation"}
                    </span>
                  </td>
                  <td>
                    <button
                      className="btn"
                      type="button"
                      onClick={() => onPlayFrom(Math.max(0, pause.atSeconds - 2))}
                    >
                      Play from here
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}

const CHART = { width: 640, height: 230, left: 44, right: 16, top: 18, bottom: 34 };
const WPM_MIN = 100;
const WPM_MAX = 200;
const WPM_GRID = [100, 125, 150, 175, 200];

function tickAnchor(idx: number, last: number): "start" | "end" | "middle" {
  if (idx === 0) return "start";
  return idx === last ? "end" : "middle";
}

function PaceChart({ values }: { values: number[] }) {
  const { width, height, left, right, top, bottom } = CHART;
  const last = values.length - 1;
  const x = (index: number) => left + (index / Math.max(1, last)) * (width - left - right);
  const y = (val: number) =>
    top + (1 - (val - WPM_MIN) / (WPM_MAX - WPM_MIN)) * (height - top - bottom);
  const pts = values.map((val, index) => `${x(index)},${y(val)}`).join(" ");
  const areaPoints = `${left},${y(WPM_MIN)} ${pts} ${x(last)},${y(WPM_MIN)}`;

  return (
    <svg
      className="chart"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`Words per minute in 30 second blocks, from ${values[0]} to ${values[last]}`}
    >
      {WPM_GRID.map((val) => (
        <g key={val}>
          <line className="grid" x1={left} x2={width - right} y1={y(val)} y2={y(val)} />
          <text x={left - 8} y={y(val) + 4} textAnchor="end">
            {val}
          </text>
        </g>
      ))}
      {[0, 4, 8, last].map((idx) => (
        <text key={idx} x={x(idx)} y={height - 12} textAnchor={tickAnchor(idx, last)}>
          {formatClock(idx * 30).replace(/^0/, "")}
        </text>
      ))}
      <polygon className="area" points={areaPoints} opacity={0.7} />
      <polyline className="line" points={pts} />
      {values.map((val, idx) => (
        <circle
          key={idx}
          className="pt"
          cx={x(idx)}
          cy={y(val)}
          r={idx === 0 || idx === last ? 5 : 3}
        />
      ))}
      <text className="lab" x={x(0)} y={y(values[0]) - 10} textAnchor="start">
        {values[0]}
      </text>
      <text className="lab" x={x(last)} y={y(values[last]) - 10} textAnchor="end">
        {values[last]}
      </text>
    </svg>
  );
}

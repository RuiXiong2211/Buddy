import type { ReactNode } from "react";
import type { DeliveryMetrics } from "../api";
import { formatMmSs } from "../utils/format";

function windowLabel(within: DeliveryMetrics["within_window"]): string {
  if (within === "under") return "Under target window";
  if (within === "over") return "Over target window";
  return "Within target window";
}

export function DeliveryReportPanel({
  metrics,
  track,
}: {
  metrics?: DeliveryMetrics | null;
  track?: ReactNode;
}) {
  if (!metrics) {
    return (
      <section className="card">
        <p className="dim">
          No delivery metrics were recorded. Press Finish and hear evaluation at the end of a speech
          to get pace and filler counts.
        </p>
      </section>
    );
  }

  const fillerEntries = Object.entries(metrics.filler_counts);
  const maxFillerCount = Math.max(1, ...fillerEntries.map(([, count]) => count));
  const windowRange = `${formatMmSs(metrics.target_window.min_s)} to ${formatMmSs(metrics.target_window.max_s)}`;
  const pausePositions = Array.isArray(metrics.pause_positions_ms)
    ? metrics.pause_positions_ms.map((ms) => formatMmSs(Math.round(Math.max(0, ms) / 1000)))
    : [];
  const hasLeadIn = typeof metrics.lead_in_s === "number";
  const hasTrailing = typeof metrics.trailing_s === "number";

  return (
    <section className="stack">
      <div className="card stack">
        <div className="row">
          <h2>Delivery</h2>
          <span className="tag">{windowLabel(metrics.within_window)}</span>
        </div>
        <div className="tiles">
          <div className="tile">
            <span className="v">{formatMmSs(Math.round(metrics.duration_s))}</span>
            <span className="l">Duration (target {windowRange})</span>
          </div>
          <div className="tile">
            <span className="v">{metrics.words_per_minute}</span>
            <span className="l">Words per minute ({metrics.total_words} words)</span>
          </div>
          <div className="tile">
            <span className="v">{metrics.filler_total}</span>
            <span className="l">Filler words ({metrics.filler_per_minute}/min)</span>
          </div>
          <div className="tile">
            <span className="v">
              {metrics.pauses_measured && metrics.long_pauses !== null
                ? String(metrics.long_pauses)
                : "Not measured"}
            </span>
            <span className="l">
              {pausePositions.length > 0
                ? `Long pauses (2 s+) at ${pausePositions.join(", ")}`
                : "Long pauses (2 s+)"}
            </span>
          </div>
        </div>
        {track}
        {(hasLeadIn || hasTrailing) && (
          <p className="dim" style={{ fontSize: "0.8125rem" }} data-testid="silence-summary">
            {hasLeadIn ? `Lead-in silence: ${metrics.lead_in_s!.toFixed(1)} s` : ""}
            {hasLeadIn && hasTrailing ? " · " : ""}
            {hasTrailing ? `Trailing silence: ${metrics.trailing_s!.toFixed(1)} s` : ""} (not
            counted as mid-speech pauses)
          </p>
        )}
        <p className="faint" style={{ fontSize: "0.8125rem" }}>
          Pace is measured in words per minute over the whole speech (silence included).
        </p>
      </div>

      <div className="card stack">
        <h2>Filler word breakdown</h2>
        {fillerEntries.length === 0 ? (
          <p className="dim">No hesitation or discourse fillers were detected in the transcript.</p>
        ) : (
          <div className="bars">
            {fillerEntries.map(([word, count]) => (
              <div className="bar" key={word}>
                <span>{word}</span>
                <span className="b">
                  <i style={{ width: `${(count / maxFillerCount) * 100}%` }} />
                </span>
                <span className="mono">{count}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}

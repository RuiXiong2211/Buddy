import { useEffect, useState } from "react";
import type { TimerSignalKind } from "../protocol/messages";
import { formatClock } from "../utils/format";

const INTERVIEW_MINUTES = 60;
const INTERVIEW_WRAP_UP_LEAD_MINUTES = 5;
const DRILL_WRAP_UP_LEAD_MINUTES = 1;

export interface InterviewClockProps {
  initialSeconds?: number;
  syncedMs?: number;
  active: boolean;
  timerSignals?: TimerSignalKind[];
  limitMinutes?: number;
}

export function InterviewClock({
  initialSeconds = 0,
  syncedMs,
  active,
  timerSignals = [],
  limitMinutes = INTERVIEW_MINUTES,
}: InterviewClockProps) {
  const [seconds, setSeconds] = useState<number>(initialSeconds);

  useEffect(() => {
    if (syncedMs === undefined) return;
    const syncedSeconds = Math.floor(syncedMs / 1000);
    setSeconds((prev) => Math.max(prev, syncedSeconds));
  }, [syncedMs]);

  useEffect(() => {
    if (!active) return;
    const timer = setInterval(() => {
      setSeconds((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [active]);

  const isFullInterview = limitMinutes === INTERVIEW_MINUTES;
  const wrapUpLead = isFullInterview ? INTERVIEW_WRAP_UP_LEAD_MINUTES : DRILL_WRAP_UP_LEAD_MINUTES;
  const limitSeconds = limitMinutes * 60;
  const timeUp = seconds >= limitSeconds || timerSignals.includes("time_up");
  const wrapUp =
    !timeUp && (seconds >= limitSeconds - wrapUpLead * 60 || timerSignals.includes("wrap_up"));
  const pct = Math.min(100, (seconds / limitSeconds) * 100);
  const barClass = timeUp ? "tbar over" : wrapUp ? "tbar wrap" : "tbar";

  return (
    <>
      <div className="row" style={{ gap: 8, alignItems: "baseline" }}>
        <span className="clock" aria-label={`Active time, of ${limitMinutes} minutes`}>
          <span data-testid="interview-clock">{formatClock(seconds)}</span>
          <span className="of"> / {isFullInterview ? "1 h" : `${limitMinutes} min`}</span>
        </span>
      </div>
      <div
        className={barClass}
        role="progressbar"
        aria-label="Interview time used"
        aria-valuemin={0}
        aria-valuemax={limitMinutes}
        aria-valuenow={Math.round(seconds / 60)}
      >
        <i style={{ width: `${pct}%` }} />
      </div>
      {wrapUp && (
        <div className="banner warn" role="status" data-testid="wrap-up-banner">
          <div className="grow">
            <b>
              {wrapUpLead} {wrapUpLead === 1 ? "minute" : "minutes"} left.
            </b> The agent is wrapping up: it stops opening new topics and asks
            for your summary and biggest risk.
          </div>
        </div>
      )}
      {timeUp && (
        <div className="banner warn" role="status" data-testid="time-up-banner">
          <div className="grow">
            <b>Time is up.</b> The agent closes after this answer. You can keep going; the clock
            keeps counting.
          </div>
        </div>
      )}
    </>
  );
}

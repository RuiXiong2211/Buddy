import { useEffect, useState } from "react";
import type { TimerSignalKind } from "../protocol/messages";
import { formatClock } from "../utils/format";

export const INTERVIEW_WRAP_UP_SECONDS = 3300;
export const INTERVIEW_LIMIT_SECONDS = 3600;

export interface InterviewClockProps {
  initialSeconds?: number;
  syncedMs?: number;
  active: boolean;
  timerSignals?: TimerSignalKind[];
}

export function InterviewClock({
  initialSeconds = 0,
  syncedMs,
  active,
  timerSignals = [],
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

  const timeUp = seconds >= INTERVIEW_LIMIT_SECONDS || timerSignals.includes("time_up");
  const wrapUp =
    !timeUp && (seconds >= INTERVIEW_WRAP_UP_SECONDS || timerSignals.includes("wrap_up"));
  const pct = Math.min(100, (seconds / INTERVIEW_LIMIT_SECONDS) * 100);
  const barClass = timeUp ? "tbar over" : wrapUp ? "tbar wrap" : "tbar";

  return (
    <>
      <div className="row" style={{ gap: 8, alignItems: "baseline" }}>
        <span className="clock" aria-label="Active time, of 60 minutes">
          <span data-testid="interview-clock">{formatClock(seconds)}</span>
          <span className="of"> / 1 h</span>
        </span>
      </div>
      <div
        className={barClass}
        role="progressbar"
        aria-label="Interview time used"
        aria-valuemin={0}
        aria-valuemax={60}
        aria-valuenow={Math.round(seconds / 60)}
      >
        <i style={{ width: `${pct}%` }} />
      </div>
      {wrapUp && (
        <div className="banner warn" role="status" data-testid="wrap-up-banner">
          <div className="grow">
            <b>5 minutes left.</b> The agent is wrapping up: it stops opening new topics and asks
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

import type { ToastmastersPresetConfig } from "../audio/chimes";
import { formatMmSs } from "../utils/format";
import "../styles/toastmasters-live.css";

export type TimingSignal = "none" | "green" | "yellow" | "red" | "overtime";

const SIGNAL_WORDS: Record<TimingSignal, [string, string]> = {
  none: ["Before green", "keep going"],
  green: ["GREEN", "in the window"],
  yellow: ["YELLOW", "start wrapping up"],
  red: ["RED", "finish now"],
  overtime: ["OVERTIME", ""],
};

export function signalWords(signal: TimingSignal): string {
  const [head, tail] = SIGNAL_WORDS[signal];
  return tail ? `${head} · ${tail}` : head;
}

function minSec(seconds: number): string {
  return formatMmSs(seconds).replace(/^0/, "");
}

interface Props {
  signal: TimingSignal;
  elapsedSeconds: number;
  cfg: ToastmastersPresetConfig;
}

export function TimingLight({ signal, elapsedSeconds, cfg }: Props) {
  const words = signalWords(signal);
  return (
    <div className="timing-card" data-signal={signal} data-testid="timing-card">
      <div className="timing-readout" aria-label="Elapsed time">
        {formatMmSs(elapsedSeconds)}
      </div>
      <div className="timing-state" data-testid="timing-state">
        {words}
      </div>
      <div className="timing-next">
        {signal === "none" && `Green at ${minSec(cfg.green)} · `}Yellow at {minSec(cfg.yellow)} · Red at{" "}
        {minSec(cfg.red)}
      </div>
      <div className="sr-only" role="status" aria-live="polite" data-testid="timing-announce">
        {`Timing light: ${words}`}
      </div>
    </div>
  );
}

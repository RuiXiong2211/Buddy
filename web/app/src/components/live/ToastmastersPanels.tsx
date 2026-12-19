import type { DeliveryMetrics } from "../../api";
import type { ToastmastersPresetConfig } from "../../audio/chimes";
import { formatMmSs } from "../../utils/format";

export function DeliveryTiles({ metrics }: { metrics: DeliveryMetrics }) {
  const pauses =
    metrics.pauses_measured && metrics.long_pauses !== null
      ? String(metrics.long_pauses)
      : "Not measured";
  return (
    <div className="tiles" data-testid="delivery-tiles">
      <div className="tile">
        <span className="v" data-testid="tile-wpm">
          {Math.round(metrics.words_per_minute)}
        </span>
        <span className="l">Words per minute</span>
      </div>
      <div className="tile">
        <span className="v" data-testid="tile-fillers">
          {metrics.filler_total}
        </span>
        <span className="l">Fillers ({metrics.filler_per_minute}/min)</span>
      </div>
      <div className="tile">
        <span className="v" data-testid="tile-pauses">
          {pauses}
        </span>
        <span className="l">Long pauses</span>
      </div>
    </div>
  );
}

const SEGMENT_CLASSES = ["seg-under", "seg-green", "seg-yellow", "seg-red", "seg-over"];

function percentOf(seconds: number, cfg: ToastmastersPresetConfig): string {
  return `${(seconds / cfg.end) * 100}%`;
}

export function SpeechTrack({
  cfg,
  elapsedSeconds,
}: {
  cfg: ToastmastersPresetConfig;
  elapsedSeconds: number;
}) {
  const bounds = [0, cfg.green, cfg.yellow, cfg.red, cfg.over, cfg.end];
  const marks: Array<[number, string]> = [
    [cfg.green, "Green"],
    [cfg.yellow, "Yellow"],
    [cfg.red, "Red"],
    [cfg.over, "Over"],
  ];
  const markerLeft = Math.min(100, (elapsedSeconds / cfg.end) * 100);
  return (
    <div>
      <div className="track" aria-hidden="true">
        {SEGMENT_CLASSES.map((cls, idx) => (
          <i key={cls} className={cls} style={{ width: percentOf(bounds[idx + 1] - bounds[idx], cfg) }} />
        ))}
        <div className="head-marker" style={{ left: `calc(${markerLeft}% - 1px)` }} />
      </div>
      <div className="ticks" aria-hidden="true">
        {marks.map(([sec, label]) => (
          <span
            key={sec}
            className={label === "Over" ? "tick-over" : undefined}
            style={{ left: percentOf(sec, cfg) }}
          >
            {formatMmSs(sec).replace(/^0/, "")}
          </span>
        ))}
      </div>
    </div>
  );
}

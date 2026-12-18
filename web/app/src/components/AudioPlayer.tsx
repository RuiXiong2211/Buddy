import { useEffect, useRef } from "react";
import { formatClock } from "../utils/format";

export interface SeekMarker {
  atSeconds: number;
  kind: "cut" | "pause";
}

export interface AudioPlayerProps {
  totalSeconds: number;
  positionSeconds: number;
  playing: boolean;
  markers: SeekMarker[];
  legend: Array<{ color: string; label: string }>;
  onSeek: (seconds: number) => void;
  onTogglePlay: () => void;
}

export function AudioPlayer({
  totalSeconds,
  positionSeconds,
  playing,
  markers,
  legend,
  onSeek,
  onTogglePlay,
}: AudioPlayerProps) {
  const seekRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!playing) return;
    const id = setInterval(() => {
      if (positionSeconds >= totalSeconds) {
        onTogglePlay();
        return;
      }
      onSeek(Math.min(totalSeconds, positionSeconds + 1));
    }, 1000);
    return () => clearInterval(id);
  }, [playing, positionSeconds, totalSeconds, onSeek, onTogglePlay]);

  const pct = totalSeconds > 0 ? Math.min(100, (positionSeconds / totalSeconds) * 100) : 0;

  function handleSeekClick(event: React.MouseEvent<HTMLDivElement>) {
    const el = seekRef.current;
    if (!el || totalSeconds <= 0) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0) return;
    const next = ((event.clientX - rect.left) / rect.width) * totalSeconds;
    onSeek(Math.max(0, Math.min(totalSeconds, next)));
  }

  function handleSeekKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
    if (event.key === "ArrowRight") {
      onSeek(Math.min(totalSeconds, positionSeconds + 5));
    } else if (event.key === "ArrowLeft") {
      onSeek(Math.max(0, positionSeconds - 5));
    }
  }

  return (
    <>
      <div className="player" role="group" aria-label="Playback">
        <button
          className="btn primary"
          type="button"
          aria-label={playing ? "Pause" : "Play"}
          onClick={onTogglePlay}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <span className="mono" style={{ minWidth: "5.5ch" }}>
          {formatClock(positionSeconds)}
        </span>
        <div
          ref={seekRef}
          className="seek"
          role="slider"
          tabIndex={0}
          aria-label="Seek"
          aria-valuemin={0}
          aria-valuemax={totalSeconds}
          aria-valuenow={Math.round(positionSeconds)}
          onClick={handleSeekClick}
          onKeyDown={handleSeekKeyDown}
        >
          <div className="fill" style={{ width: `${pct}%` }} />
          <div className="knob" style={{ left: `${pct}%` }} />
          {markers.map((marker, index) => (
            <div
              key={`${marker.kind}-${marker.atSeconds}-${index}`}
              className={`mk ${marker.kind}`}
              style={{
                left: `${totalSeconds > 0 ? (marker.atSeconds / totalSeconds) * 100 : 0}%`,
              }}
            />
          ))}
        </div>
        <span className="mono dim">{formatClock(totalSeconds)}</span>
      </div>
      {legend.length > 0 && (
        <div className="legend" style={{ margin: "-6px 0 14px" }}>
          {legend.map((item) => (
            <span key={item.label}>
              <i style={{ background: item.color }} />
              {item.label}
            </span>
          ))}
        </div>
      )}
    </>
  );
}

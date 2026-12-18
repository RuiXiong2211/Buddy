import "../styles/review.css";
import { useCallback, useEffect, useImperativeHandle, useRef, useState, type Ref } from "react";
import type { AudioFormat, SessionAudio } from "../api";
import { formatClock } from "../utils/format";

export const PLAYBACK_RATES = [0.75, 1, 1.25, 1.5];
export const OPUS_MIME = 'audio/ogg; codecs="opus"';
const SEEK_STEP_SECONDS = 5;
const INTERACTIVE_TAGS = new Set(["INPUT", "TEXTAREA", "SELECT", "BUTTON", "A", "AUDIO"]);
const INTERACTIVE_ROLES = new Set(["tab", "slider", "button", "textbox", "searchbox"]);

export interface AudioSource {
  url: string;
  format: AudioFormat;
}

export interface AudioMarker {
  atSeconds: number;
  label: string;
}

export interface SessionAudioPlayerHandle {
  playFrom: (seconds: number) => void;
}

export interface SessionAudioPlayerProps {
  audio: SessionAudio | undefined;
  markers?: AudioMarker[];
  onPosition?: (seconds: number) => void;
  ref?: Ref<SessionAudioPlayerHandle>;
}

export function hasPlayableAudio(audio: SessionAudio | undefined): boolean {
  return audio !== undefined && audio.recorded && audio.formats.length > 0;
}

export function pickAudioSource(
  audio: SessionAudio,
  canPlay: (type: string) => boolean,
): AudioSource | null {
  const opusUrl = audio.urls.opus;
  const wavUrl = audio.urls.wav;
  if (opusUrl && (canPlay(OPUS_MIME) || !wavUrl)) return { url: opusUrl, format: "opus" };
  if (wavUrl) return { url: wavUrl, format: "wav" };
  return null;
}

function browserCanPlay(type: string): boolean {
  if (typeof document === "undefined") return true;
  return document.createElement("audio").canPlayType(type) !== "";
}

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (INTERACTIVE_TAGS.has(target.tagName) || target.isContentEditable) return true;
  const role = target.getAttribute("role");
  return role !== null && INTERACTIVE_ROLES.has(role);
}

function useSpaceToggle(toggle: () => void) {
  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (event.key !== " " || event.defaultPrevented) return;
      if (event.ctrlKey || event.metaKey || event.altKey) return;
      if (isTypingTarget(event.target)) return;
      event.preventDefault();
      toggle();
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [toggle]);
}

function playQuietly(el: HTMLAudioElement): void {
  const result = el.play() as Promise<void> | undefined;
  result?.catch(() => undefined);
}

function PlayerMessage({ text }: { text: string }) {
  return (
    <section className="card session-audio-message" role="status">
      <p className="dim">{text}</p>
    </section>
  );
}

export function SessionAudioPlayer({ audio, markers = [], onPosition, ref }: SessionAudioPlayerProps) {
  const mediaRef = useRef<HTMLAudioElement | null>(null);
  const seekRef = useRef<HTMLDivElement | null>(null);
  const positionRef = useRef(0);
  const playingRef = useRef(false);
  const lastUrlRef = useRef<string | null>(null);
  const [position, setPosition] = useState(0);
  const [mediaDuration, setMediaDuration] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [rate, setRate] = useState(1);
  const [failed, setFailed] = useState(false);

  const source = audio && audio.recorded ? pickAudioSource(audio, browserCanPlay) : null;
  const sourceUrl = source?.url ?? null;
  const total =
    mediaDuration > 0 && Number.isFinite(mediaDuration) ? mediaDuration : (audio?.durationSeconds ?? 0);

  const reportPosition = useCallback(
    (seconds: number) => {
      positionRef.current = seconds;
      setPosition(seconds);
      onPosition?.(seconds);
    },
    [onPosition],
  );

  const seekTo = useCallback(
    (seconds: number) => {
      const el = mediaRef.current;
      if (!el) return;
      const bounded = Math.max(0, Number.isFinite(seconds) ? seconds : 0);
      el.currentTime = bounded;
      reportPosition(bounded);
    },
    [reportPosition],
  );

  const toggle = useCallback(() => {
    const el = mediaRef.current;
    if (!el || !sourceUrl) return;
    if (el.paused) playQuietly(el);
    else el.pause();
  }, [sourceUrl]);

  useImperativeHandle(
    ref,
    () => ({
      playFrom(seconds: number) {
        const el = mediaRef.current;
        if (!el) return;
        seekTo(seconds);
        playQuietly(el);
      },
    }),
    [seekTo],
  );

  useSpaceToggle(toggle);

  useEffect(() => {
    const el = mediaRef.current;
    const previous = lastUrlRef.current;
    lastUrlRef.current = sourceUrl;
    if (!el || !sourceUrl || previous === null || previous === sourceUrl) return;
    const resumeAt = positionRef.current;
    const wasPlaying = playingRef.current;
    setFailed(false);
    const restore = () => {
      el.currentTime = resumeAt;
      el.playbackRate = rate;
      if (wasPlaying) playQuietly(el);
    };
    el.addEventListener("loadedmetadata", restore, { once: true });
    return () => el.removeEventListener("loadedmetadata", restore);
  }, [sourceUrl, rate]);

  if (!audio) return null;
  if (!audio.recorded) return <PlayerMessage text="No audio was recorded for this session." />;
  if (!source) return <PlayerMessage text="The audio for this session is not available." />;

  const pct = total > 0 ? Math.min(100, (position / total) * 100) : 0;
  const compressing =
    source.format === "wav" &&
    (audio.compression === "pending" || audio.compression === "running");

  function handleSeekClick(event: React.MouseEvent<HTMLDivElement>) {
    const rect = seekRef.current?.getBoundingClientRect();
    if (!rect || rect.width <= 0 || total <= 0) return;
    seekTo(Math.min(total, ((event.clientX - rect.left) / rect.width) * total));
  }

  function handleSeekKeyDown(event: React.KeyboardEvent<HTMLDivElement>) {
    if (event.key === "ArrowRight") seekTo(Math.min(total, position + SEEK_STEP_SECONDS));
    else if (event.key === "ArrowLeft") seekTo(Math.max(0, position - SEEK_STEP_SECONDS));
    else if (event.key === "Home") seekTo(0);
    else if (event.key === "End") seekTo(total);
    else return;
    event.preventDefault();
  }

  function handleRate(event: React.ChangeEvent<HTMLSelectElement>) {
    const next = Number(event.target.value);
    setRate(next);
    if (mediaRef.current) mediaRef.current.playbackRate = next;
  }

  return (
    <>
      <div className="player session-audio" role="group" aria-label="Session audio">
        <audio
          ref={mediaRef}
          src={source.url}
          preload="metadata"
          data-format={source.format}
          onTimeUpdate={(event) => reportPosition(event.currentTarget.currentTime)}
          onPlay={() => {
            playingRef.current = true;
            setPlaying(true);
          }}
          onPause={() => {
            playingRef.current = false;
            setPlaying(false);
          }}
          onEnded={() => {
            playingRef.current = false;
            setPlaying(false);
          }}
          onLoadedMetadata={(event) => setMediaDuration(event.currentTarget.duration)}
          onDurationChange={(event) => setMediaDuration(event.currentTarget.duration)}
          onError={() => setFailed(true)}
        />
        <button
          className="btn primary"
          type="button"
          aria-label={playing ? "Pause" : "Play"}
          onClick={toggle}
        >
          {playing ? "Pause" : "Play"}
        </button>
        <span className="mono session-audio-time">{formatClock(position)}</span>
        <div
          ref={seekRef}
          className="seek"
          role="slider"
          tabIndex={0}
          aria-label="Seek"
          aria-valuemin={0}
          aria-valuemax={Math.round(total)}
          aria-valuenow={Math.round(position)}
          aria-valuetext={`${formatClock(position)} of ${formatClock(total)}`}
          onClick={handleSeekClick}
          onKeyDown={handleSeekKeyDown}
        >
          <div className="fill" style={{ width: `${pct}%` }} />
          <div className="knob" style={{ left: `${pct}%` }} />
          {markers.map((marker, index) => (
            <div
              key={`${marker.atSeconds}-${index}`}
              className="mk cut"
              title={marker.label}
              style={{ left: `${total > 0 ? (marker.atSeconds / total) * 100 : 0}%` }}
            />
          ))}
        </div>
        <span className="mono dim session-audio-time">{formatClock(total)}</span>
        <select
          className="session-audio-rate"
          aria-label="Playback speed"
          value={rate}
          onChange={handleRate}
        >
          {PLAYBACK_RATES.map((item) => (
            <option key={item} value={item}>
              {item}x
            </option>
          ))}
        </select>
      </div>
      {compressing && (
        <p className="faint session-audio-note" role="status">
          Compressing audio. It plays from the full-size copy until that finishes.
        </p>
      )}
      {failed && (
        <p className="session-audio-note" role="alert">
          This browser could not play the audio.
        </p>
      )}
      {markers.length > 0 && (
        <div className="legend session-audio-legend">
          <span>
            <i style={{ background: "var(--bad)" }} />
            Where the agent was interrupted
          </span>
        </div>
      )}
    </>
  );
}

export interface TurnSpan {
  audioStart?: number;
  audioEnd?: number;
}

export function activeTurnIndex(turns: TurnSpan[], seconds: number): number {
  for (let i = turns.length - 1; i >= 0; i -= 1) {
    const { audioStart, audioEnd } = turns[i];
    if (audioStart === undefined || audioEnd === undefined) continue;
    if (seconds >= audioStart && seconds < audioEnd) return i;
  }
  return -1;
}

export function isNearViewport(rect: { top: number; bottom: number }, height: number): boolean {
  const margin = height * 0.5;
  return rect.bottom > -margin && rect.top < height + margin;
}

export function TurnSeekButton({
  label,
  onPlay,
  children,
}: {
  label: string;
  onPlay: () => void;
  children: React.ReactNode;
}) {
  return (
    <button type="button" className="turn-seek" aria-label={label} onClick={onPlay}>
      {children}
    </button>
  );
}

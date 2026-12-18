import { useCallback, useEffect, useRef, useState } from "react";
import type { SessionAudio, VoiceAgentApi } from "../api";
import {
  activeTurnIndex,
  isNearViewport,
  type AudioMarker,
  type SessionAudioPlayerHandle,
  type TurnSpan,
} from "../components/SessionAudioPlayer";

export interface SeekableTurn extends TurnSpan {
  cut?: number;
}

export function turnMarkers(turns: SeekableTurn[]): AudioMarker[] {
  return turns
    .filter((turn) => turn.audioStart !== undefined && turn.cut !== undefined)
    .map((turn) => ({
      atSeconds: (turn.audioStart ?? 0) + (turn.cut ?? 0),
      label: "The agent was interrupted here",
    }));
}

export function useTranscriptAudio<T extends SeekableTurn>(turns: T[], enabled: boolean) {
  const playerRef = useRef<SessionAudioPlayerHandle>(null);
  const rows = useRef(new Map<T, HTMLElement>());
  const turnsRef = useRef(turns);
  turnsRef.current = turns;
  const [activeIndex, setActiveIndex] = useState(-1);

  const onPosition = useCallback((seconds: number) => {
    setActiveIndex(activeTurnIndex(turnsRef.current, seconds));
  }, []);

  useEffect(() => {
    if (activeIndex < 0) return;
    const row = rows.current.get(turnsRef.current[activeIndex]);
    if (!row || typeof row.scrollIntoView !== "function") return;
    if (isNearViewport(row.getBoundingClientRect(), window.innerHeight)) {
      row.scrollIntoView({ block: "nearest", behavior: "smooth" });
    }
  }, [activeIndex]);

  const playTurn = useCallback((turn: T) => {
    if (turn.audioStart !== undefined) playerRef.current?.playFrom(turn.audioStart);
  }, []);

  const registerRow = useCallback(
    (turn: T) => (el: HTMLElement | null) => {
      if (el) rows.current.set(turn, el);
      else rows.current.delete(turn);
    },
    [],
  );

  const resetActive = useCallback(() => setActiveIndex(-1), []);

  const isSeekable = (turn: T) => enabled && turn.audioStart !== undefined;
  const activeTurn = activeIndex >= 0 ? (turns[activeIndex] ?? null) : null;
  return { playerRef, onPosition, playTurn, registerRow, isSeekable, activeTurn, resetActive };
}

export const AUDIO_POLL_MS = 3000;

export function useAudioStatusPolling(
  api: VoiceAgentApi,
  sessionId: string,
  audio: SessionAudio | undefined,
  apply: (audio: SessionAudio) => void,
) {
  const status = audio?.compression;
  const pending = status === "pending" || status === "running";
  useEffect(() => {
    if (!pending || !api.getSessionAudio) return;
    const timer = setInterval(() => {
      void api
        .getSessionAudio?.(sessionId)
        .then((next) => {
          if (next) apply(next);
        })
        .catch(() => undefined);
    }, AUDIO_POLL_MS);
    return () => clearInterval(timer);
  }, [api, sessionId, pending, apply]);
}

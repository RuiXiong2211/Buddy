import { useCallback, useEffect, useRef, useState } from "react";
import type { SessionAudio, SessionDetail, VoiceAgentApi } from "../api";
import { hasPlayableAudio } from "../components/SessionAudioPlayer";
import { errorMessage } from "../utils/errors";
import { useMountedRef } from "./useMountedRef";
import { useAudioStatusPolling, useTranscriptAudio, type SeekableTurn } from "./useTranscriptAudio";

export function useReviewSession<T extends SessionDetail>(
  api: VoiceAgentApi,
  id: string,
  mode: T["mode"],
) {
  const [detail, setDetail] = useState<T | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const mountedRef = useMountedRef();

  const reload = useCallback(() => {
    setDetail(null);
    setLoadError(null);
    void api
      .getSession(id)
      .then((loaded) => {
        if (!mountedRef.current) return;
        if (loaded?.mode !== mode) {
          setLoadError("Session not found.");
          return;
        }
        setDetail(loaded as T);
      })
      .catch((err) => {
        if (mountedRef.current) setLoadError(errorMessage(err, "Could not load session."));
      });
  }, [api, id, mode, mountedRef]);

  useEffect(() => {
    reload();
  }, [reload]);

  const applyAudio = useCallback(
    (audio: SessionAudio) => setDetail((prev) => (prev ? { ...prev, audio } : prev)),
    [],
  );
  useAudioStatusPolling(api, id, detail?.audio, applyAudio);

  return { detail, setDetail, loadError, reload };
}

function parseNonNegativeInt(raw: string | null): number | null {
  if (!raw) return null;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : null;
}

export function useReviewTranscript<T extends SeekableTurn>(
  detail: (SessionDetail & { turns: T[] }) | null,
  searchParams: URLSearchParams,
  activeTab: string | null,
) {
  const audio = useTranscriptAudio(
    detail?.turns ?? [],
    !detail?.isMock && hasPlayableAudio(detail?.audio),
  );
  const [highlightedTurn, setHighlightedTurn] = useState<number | null>(null);
  const rowsRef = useRef(new Map<number, HTMLDivElement>());
  const soughtKeyRef = useRef<string | null>(null);
  const turnParam = searchParams.get("turn");
  const atMs = parseNonNegativeInt(searchParams.get("at_ms"));
  const transcriptShown = activeTab === "transcript";
  const { resetActive, playerRef } = audio;

  useEffect(() => {
    resetActive();
  }, [activeTab, resetActive]);

  useEffect(() => {
    const turn = parseNonNegativeInt(turnParam);
    if (turn) setHighlightedTurn(turn);
  }, [turnParam]);

  useEffect(() => {
    if (!detail || detail.isMock || atMs === null || !hasPlayableAudio(detail.audio)) return;
    const seekKey = `${detail.session.id}:${turnParam ?? ""}:${atMs}`;
    if (soughtKeyRef.current === seekKey) return;
    soughtKeyRef.current = seekKey;
    playerRef.current?.playFrom(atMs / 1000);
  }, [detail, atMs, turnParam, playerRef]);

  useEffect(() => {
    if (highlightedTurn === null || !transcriptShown) return;
    rowsRef.current
      .get(highlightedTurn)
      ?.scrollIntoView?.({ behavior: "smooth", block: "center" });
  }, [highlightedTurn, transcriptShown, detail]);

  const rowRef = useCallback(
    (turn: T, turnNumber: number) => {
      const audioRef = audio.registerRow(turn);
      return (node: HTMLDivElement | null) => {
        audioRef(node);
        if (node) rowsRef.current.set(turnNumber, node);
        else rowsRef.current.delete(turnNumber);
      };
    },
    [audio],
  );

  return { audio, highlightedTurn, setHighlightedTurn, rowRef };
}

export type ReviewTranscript<T extends SeekableTurn> = ReturnType<typeof useReviewTranscript<T>>;

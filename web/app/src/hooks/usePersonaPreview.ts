import { useCallback, useEffect, useRef, useState } from "react";
import type { PersonaId, VoiceAgentApi } from "../api";
import { errorMessage } from "../utils/errors";

const PLAYBACK_FAILED = "Your browser could not play the voice. Check that this tab is allowed to play sound.";

function canPlayBlobs(): boolean {
  return typeof URL.createObjectURL === "function" && typeof Audio !== "undefined";
}

function playUntilDone(blob: Blob, signal: AbortSignal): Promise<void> {
  const url = URL.createObjectURL(blob);
  const audio = new Audio(url);
  return new Promise<void>((resolve, reject) => {
    const fail = () => reject(new Error(PLAYBACK_FAILED));
    signal.addEventListener("abort", () => {
      audio.pause();
      resolve();
    });
    audio.onended = () => resolve();
    audio.onerror = fail;
    audio.play().catch(fail);
  }).finally(() => {
    audio.onended = null;
    audio.onerror = null;
    URL.revokeObjectURL(url);
  });
}

export function usePersonaPreview(api: VoiceAgentApi, onError: (message: string) => void) {
  const [previewing, setPreviewing] = useState<PersonaId | null>(null);
  const currentRef = useRef<AbortController | null>(null);

  const stop = useCallback(() => {
    currentRef.current?.abort();
    currentRef.current = null;
    setPreviewing(null);
  }, []);

  useEffect(() => stop, [stop]);

  async function preview(id: PersonaId) {
    if (!api.previewPersona) return;
    stop();
    if (previewing === id) return;
    const current = new AbortController();
    currentRef.current = current;
    setPreviewing(id);
    try {
      const blob = await api.previewPersona(id);
      if (!current.signal.aborted && canPlayBlobs()) await playUntilDone(blob, current.signal);
    } catch (error) {
      if (!current.signal.aborted) onError(errorMessage(error, "Voice preview unavailable."));
    } finally {
      if (currentRef.current === current) stop();
    }
  }

  return { previewing, canPreview: Boolean(api.previewPersona), preview, stop };
}

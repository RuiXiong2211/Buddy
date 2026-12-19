import { useCallback, useEffect, useRef, useState } from "react";
import type { PersonaId, VoiceAgentApi } from "../api";
import { errorMessage } from "../utils/errors";
import { useMountedRef } from "./useMountedRef";

function canPlayBlobs(): boolean {
  return typeof URL.createObjectURL === "function" && typeof Audio !== "undefined";
}

export function usePersonaPreview(api: VoiceAgentApi, onError: (message: string) => void) {
  const [previewing, setPreviewing] = useState<PersonaId | null>(null);
  const mountedRef = useMountedRef();
  const stopRef = useRef<(() => void) | null>(null);

  const stop = useCallback(() => {
    const current = stopRef.current;
    stopRef.current = null;
    current?.();
  }, []);

  useEffect(() => stop, [stop]);

  async function playBlob(blob: Blob) {
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    let cleaned = false;
    const cleanup = () => {
      if (cleaned) return;
      cleaned = true;
      audio.onended = null;
      audio.onerror = null;
      URL.revokeObjectURL(url);
      if (stopRef.current === stopCurrent) stopRef.current = null;
    };
    const stopCurrent = () => {
      audio.pause();
      cleanup();
    };
    stopRef.current = stopCurrent;
    audio.onended = cleanup;
    audio.onerror = cleanup;
    await audio.play().catch(cleanup);
  }

  async function preview(id: PersonaId) {
    if (!api.previewPersona || previewing) return;
    stop();
    setPreviewing(id);
    try {
      const blob = await api.previewPersona(id);
      if (mountedRef.current && canPlayBlobs()) await playBlob(blob);
    } catch (error) {
      if (mountedRef.current) onError(errorMessage(error, "Voice preview unavailable."));
    } finally {
      if (mountedRef.current) setPreviewing(null);
    }
  }

  return { previewing, canPreview: Boolean(api.previewPersona), preview, stop };
}

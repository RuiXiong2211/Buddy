import { useEffect, useRef, useState } from "react";
import type { RestoreInfo } from "../api";
import type { MicCaptureHandle } from "../audio/capture";
import type { SessionMode } from "../protocol/messages";
import { SessionClient, initialSnapshot } from "../protocol/session-client";
import { restoredTranscript } from "../utils/restore";

interface LiveSessionOptions {
  mode: SessionMode;
  sessionId?: string;
  onMount: () => void;
  onTeardown?: () => void;
  endOnLeave?: () => boolean;
}

export function useLiveSession({ mode, sessionId, onMount, onTeardown, endOnLeave }: LiveSessionOptions) {
  const [sessionState, setSessionState] = useState(() => initialSnapshot(mode, { sessionId }));
  const clientRef = useRef<SessionClient | null>(null);
  const captureRef = useRef<MicCaptureHandle | null>(null);
  const mountedRef = useRef(true);
  const captureGenRef = useRef(0);
  const unmountTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const callbacksRef = useRef({ onMount, onTeardown, endOnLeave });
  callbacksRef.current = { onMount, onTeardown, endOnLeave };

  useEffect(() => {
    mountedRef.current = true;
    if (unmountTimerRef.current !== null) {
      clearTimeout(unmountTimerRef.current);
      unmountTimerRef.current = null;
    }
    callbacksRef.current.onMount();
    return () => {
      unmountTimerRef.current = setTimeout(() => {
        unmountTimerRef.current = null;
        mountedRef.current = false;
        captureGenRef.current += 1;
        const capture = captureRef.current;
        captureRef.current = null;
        if (capture) void capture.stop();
        callbacksRef.current.onTeardown?.();
        const client = clientRef.current;
        clientRef.current = null;
        if (!client) return;
        if (callbacksRef.current.endOnLeave?.()) void client.endAndClose();
        else void client.pauseAndClose();
      }, 0);
    };
  }, []);

  function attach(client: SessionClient) {
    clientRef.current = client;
    client.subscribe(setSessionState);
    client.connect();
  }

  function nextCaptureGen(): number {
    captureGenRef.current += 1;
    return captureGenRef.current;
  }

  function isCurrentCapture(gen: number, client?: SessionClient): boolean {
    if (!mountedRef.current || captureGenRef.current !== gen) return false;
    return client === undefined || clientRef.current === client;
  }

  async function stopCapture() {
    captureGenRef.current += 1;
    const capture = captureRef.current;
    captureRef.current = null;
    if (capture) await capture.stop();
  }

  async function finishClient(): Promise<string | null> {
    const client = clientRef.current;
    const liveSessionId = client?.getState().sessionId ?? sessionState.sessionId;
    if (client) {
      await client.endAndWait();
      await client.close();
      clientRef.current = null;
    }
    return liveSessionId;
  }

  async function pauseClient() {
    const client = clientRef.current;
    clientRef.current = null;
    if (client) await client.pauseAndClose();
  }

  function dropClient() {
    const client = clientRef.current;
    clientRef.current = null;
    if (client) void client.close();
  }

  function seedFromRestore(info: RestoreInfo) {
    setSessionState((prev) =>
      prev.connection === "idle"
        ? { ...prev, transcript: restoredTranscript(info), sessionMs: info.activeDurationMs }
        : prev,
    );
  }

  const isModelsUnloadedError =
    sessionState.lastError?.code === "models_unloaded" && sessionState.connection === "closed";

  return {
    sessionState,
    setSessionState,
    clientRef,
    captureRef,
    mountedRef,
    attach,
    nextCaptureGen,
    isCurrentCapture,
    stopCapture,
    finishClient,
    pauseClient,
    dropClient,
    seedFromRestore,
    isModelsUnloadedError,
  };
}

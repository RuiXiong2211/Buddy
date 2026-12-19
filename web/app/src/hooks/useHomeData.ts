import { useCallback, useEffect, useRef, useState } from "react";
import type { SessionListItem, SystemHealth, VoiceAgentApi } from "../api";
import { isAbortError } from "../utils/errors";
import { useMountedRef } from "./useMountedRef";

export const HEALTH_POLL_NOT_READY_MS = 3000;
export const HEALTH_POLL_READY_MS = 15000;

const INITIAL_HEALTH: SystemHealth = {
  lowPowerMode: false,
  databaseRunning: true,
  modelsReady: true,
  modelsLoaded: "Checking…",
  memoryFree: "Local",
  diskFree: "Local disk",
};

const UNREACHABLE_HEALTH: SystemHealth = {
  lowPowerMode: false,
  databaseRunning: false,
  modelsReady: false,
  modelsLoaded: "Server unreachable",
  memoryFree: "Unknown",
  diskFree: "Unknown",
};

export function useHomeData(api: VoiceAgentApi) {
  const [health, setHealth] = useState<SystemHealth>(INITIAL_HEALTH);
  const [sessions, setSessions] = useState<SessionListItem[]>([]);
  const [sessionsFailed, setSessionsFailed] = useState(false);
  const mountedRef = useMountedRef();
  const abortRef = useRef<AbortController | null>(null);
  const healthInFlightRef = useRef(false);

  const loadSessions = useCallback(() => {
    void api
      .listSessions(undefined, { signal: abortRef.current?.signal })
      .then((list) => {
        if (!mountedRef.current) return;
        setSessions(list);
        setSessionsFailed(false);
      })
      .catch((err) => {
        if (!mountedRef.current || isAbortError(err)) return;
        setSessions([]);
        setSessionsFailed(true);
      });
  }, [api, mountedRef]);

  const loadHealth = useCallback(() => {
    if (healthInFlightRef.current) return;
    healthInFlightRef.current = true;
    void api
      .getHealth({ signal: abortRef.current?.signal })
      .then((next) => {
        if (mountedRef.current) setHealth(next);
      })
      .catch((err) => {
        if (mountedRef.current && !isAbortError(err)) setHealth(UNREACHABLE_HEALTH);
      })
      .finally(() => {
        healthInFlightRef.current = false;
      });
  }, [api, mountedRef]);

  useEffect(() => {
    const controller = new AbortController();
    abortRef.current = controller;
    loadHealth();
    loadSessions();
    return () => controller.abort();
  }, [loadHealth, loadSessions]);

  return { health, sessions, sessionsFailed, loadHealth, loadSessions };
}

export function useHealthRefresh(loadHealth: () => void, ready: boolean) {
  useEffect(() => {
    const timer = window.setInterval(
      loadHealth,
      ready ? HEALTH_POLL_READY_MS : HEALTH_POLL_NOT_READY_MS,
    );
    return () => window.clearInterval(timer);
  }, [ready, loadHealth]);

  useEffect(() => {
    const onVisibility = () => {
      if (document.visibilityState === "visible") loadHealth();
    };
    window.addEventListener("focus", loadHealth);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("focus", loadHealth);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [loadHealth]);
}

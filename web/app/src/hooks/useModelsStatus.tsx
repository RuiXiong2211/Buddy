import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { ModelsApiError, useApi, type ModelsStatus } from "../api";
import { errorMessage } from "../utils/errors";
import { useMountedRef } from "./useMountedRef";

export const MODELS_POLL_TRANSITION_MS = 3000;
export const MODELS_POLL_STEADY_MS = 15000;
export const MIN_TRANSITION_VISIBLE_MS = 1000;

export interface ModelsActionError {
  code: string;
  message: string;
  availableGb?: number;
  requiredGb?: number;
}

export interface ModelsContextValue {
  status: ModelsStatus | null;
  busy: boolean;
  actionError: ModelsActionError | null;
  loadingElapsedS: number;
  refresh: () => Promise<void>;
  loadModels: (options?: { force?: boolean }) => Promise<void>;
  unloadModels: () => Promise<void>;
  updateIdleUnload: (seconds: number) => Promise<void>;
  clearActionError: () => void;
  setHealthReady: (ready: boolean) => void;
}

const FALLBACK_CONTEXT: ModelsContextValue = {
  status: null,
  busy: false,
  actionError: null,
  loadingElapsedS: 0,
  refresh: async () => undefined,
  loadModels: async () => undefined,
  unloadModels: async () => undefined,
  updateIdleUnload: async () => undefined,
  clearActionError: () => undefined,
  setHealthReady: () => undefined,
};

const ModelsContext = createContext<ModelsContextValue>(FALLBACK_CONTEXT);

export function useModels(): ModelsContextValue {
  return useContext(ModelsContext);
}

function toActionError(err: unknown, fallback: string): ModelsActionError {
  if (err instanceof ModelsApiError) {
    return {
      code: err.code,
      message: err.message,
      availableGb: err.availableGb,
      requiredGb: err.requiredGb,
    };
  }
  return {
    code: "request_failed",
    message: errorMessage(err, fallback),
  };
}

function computeElapsedS(startedAt: string | null | undefined, fallbackMs: number): number {
  const base = startedAt ? Date.parse(startedAt) : NaN;
  const ref = Number.isNaN(base) ? fallbackMs : base;
  return Math.max(0, Math.floor((Date.now() - ref) / 1000));
}

export function ModelsProvider({ children }: { children: ReactNode }) {
  const api = useApi();
  const [status, setStatus] = useState<ModelsStatus | null>(null);
  const [optimisticState, setOptimisticState] = useState<"loading" | "unloading" | null>(null);
  const [healthReady, setHealthReadyState] = useState(true);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<ModelsActionError | null>(null);
  const [loadingElapsedS, setLoadingElapsedS] = useState(0);

  const mountedRef = useMountedRef();
  const inFlightRef = useRef(false);
  const abortRef = useRef<AbortController | null>(null);
  const localLoadStartRef = useRef<number>(Date.now());
  const optimisticUntilRef = useRef<number>(0);
  const optimisticTimerRef = useRef<number | null>(null);

  const clearOptimistic = useCallback(() => {
    if (optimisticTimerRef.current !== null) {
      window.clearTimeout(optimisticTimerRef.current);
      optimisticTimerRef.current = null;
    }
    setOptimisticState(null);
  }, []);

  const startOptimistic = useCallback((next: "loading" | "unloading") => {
    if (optimisticTimerRef.current !== null) {
      window.clearTimeout(optimisticTimerRef.current);
      optimisticTimerRef.current = null;
    }
    optimisticUntilRef.current = Date.now() + MIN_TRANSITION_VISIBLE_MS;
    setOptimisticState(next);
  }, []);

  const finishOptimistic = useCallback(() => {
    const remaining = optimisticUntilRef.current - Date.now();
    if (remaining <= 0) {
      clearOptimistic();
      return;
    }
    if (optimisticTimerRef.current !== null) {
      window.clearTimeout(optimisticTimerRef.current);
    }
    optimisticTimerRef.current = window.setTimeout(() => {
      optimisticTimerRef.current = null;
      if (mountedRef.current) setOptimisticState(null);
    }, remaining);
  }, [clearOptimistic]);

  const refresh = useCallback(async () => {
    if (!api.getModelsStatus || inFlightRef.current) return;
    inFlightRef.current = true;
    try {
      const next = await api.getModelsStatus({ signal: abortRef.current?.signal });
      if (!mountedRef.current) return;
      setStatus(next);
    } catch {
      undefined;
    } finally {
      inFlightRef.current = false;
    }
  }, [api]);

  useEffect(() => {
    const controller = new AbortController();
    abortRef.current = controller;
    void refresh();
    return () => {
      controller.abort();
      if (optimisticTimerRef.current !== null) {
        window.clearTimeout(optimisticTimerRef.current);
        optimisticTimerRef.current = null;
      }
    };
  }, [refresh]);

  const effectiveStatus = useMemo<ModelsStatus | null>(() => {
    if (!status) return null;
    if (optimisticState) {
      return { ...status, state: optimisticState };
    }
    return status;
  }, [status, optimisticState]);

  const needsFastPoll =
    effectiveStatus?.state === "loading" ||
    effectiveStatus?.state === "unloading" ||
    Boolean(effectiveStatus?.busy_reason) ||
    !healthReady;

  useEffect(() => {
    if (!api.getModelsStatus) return;
    const intervalMs = needsFastPoll ? MODELS_POLL_TRANSITION_MS : MODELS_POLL_STEADY_MS;
    const timer = window.setInterval(() => {
      void refresh();
    }, intervalMs);
    return () => {
      window.clearInterval(timer);
    };
  }, [api.getModelsStatus, needsFastPoll, refresh]);

  useEffect(() => {
    if (!api.getModelsStatus) return;
    const onFocus = () => void refresh();
    const onVisibility = () => {
      if (document.visibilityState === "visible") void refresh();
    };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [api.getModelsStatus, refresh]);

  useEffect(() => {
    if (effectiveStatus?.state !== "loading") {
      setLoadingElapsedS(0);
      return;
    }
    localLoadStartRef.current = Date.now();
    const update = () =>
      setLoadingElapsedS(
        computeElapsedS(effectiveStatus.loading_started_at, localLoadStartRef.current),
      );
    update();
    const timer = window.setInterval(update, 1000);
    return () => {
      window.clearInterval(timer);
    };
  }, [effectiveStatus?.state, effectiveStatus?.loading_started_at]);

  const loadModels = useCallback(
    async (options?: { force?: boolean }) => {
      if (!api.loadModels) return;
      setBusy(true);
      setActionError(null);
      startOptimistic("loading");
      try {
        const next = await api.loadModels(options);
        if (!mountedRef.current) return;
        setStatus(next);
        finishOptimistic();
      } catch (err) {
        if (!mountedRef.current) return;
        clearOptimistic();
        setActionError(toActionError(err, "Could not load models."));
      } finally {
        if (mountedRef.current) setBusy(false);
      }
    },
    [api, startOptimistic, finishOptimistic, clearOptimistic],
  );

  const unloadModels = useCallback(async () => {
    if (!api.unloadModels) return;
    setBusy(true);
    setActionError(null);
    startOptimistic("unloading");
    try {
      const next = await api.unloadModels();
      if (!mountedRef.current) return;
      setStatus(next);
      finishOptimistic();
    } catch (err) {
      if (!mountedRef.current) return;
      clearOptimistic();
      setActionError(toActionError(err, "Could not unload models."));
    } finally {
      if (mountedRef.current) setBusy(false);
    }
  }, [api, startOptimistic, finishOptimistic, clearOptimistic]);

  const updateIdleUnload = useCallback(
    async (seconds: number) => {
      if (!api.updateModelsSettings) return;
      setBusy(true);
      setActionError(null);
      try {
        const next = await api.updateModelsSettings(seconds);
        if (!mountedRef.current) return;
        setStatus(next);
      } catch (err) {
        if (!mountedRef.current) return;
        setActionError(toActionError(err, "Could not update idle unload setting."));
      } finally {
        if (mountedRef.current) setBusy(false);
      }
    },
    [api],
  );

  const clearActionError = useCallback(() => setActionError(null), []);
  const setHealthReady = useCallback((ready: boolean) => setHealthReadyState(ready), []);

  const value = useMemo<ModelsContextValue>(
    () => ({
      status: effectiveStatus,
      busy,
      actionError,
      loadingElapsedS,
      refresh,
      loadModels,
      unloadModels,
      updateIdleUnload,
      clearActionError,
      setHealthReady,
    }),
    [
      effectiveStatus,
      busy,
      actionError,
      loadingElapsedS,
      refresh,
      loadModels,
      unloadModels,
      updateIdleUnload,
      clearActionError,
      setHealthReady,
    ],
  );

  return <ModelsContext.Provider value={value}>{children}</ModelsContext.Provider>;
}

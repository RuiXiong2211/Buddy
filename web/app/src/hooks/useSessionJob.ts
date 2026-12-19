import { useCallback, useEffect, useState } from "react";
import type { SessionDetail, VoiceAgentApi } from "../api";
import { useMountedRef } from "./useMountedRef";

export const SESSION_JOB_POLL_MS = 3000;

type JobStatus = { status?: string } | undefined;

export function isJobActive(job: JobStatus): boolean {
  return job?.status === "pending" || job?.status === "running";
}

interface SessionJobOptions<T extends SessionDetail, R> {
  api: VoiceAgentApi;
  sessionId: string;
  detail: T | null;
  expectedMode: T["mode"];
  setDetail: (updater: (prev: T | null) => T | null) => void;
  job: (detail: T) => JobStatus;
  retry: (sessionId: string) => Promise<R>;
  applyRetry: (prev: T, result: R) => T;
}

export function useSessionJob<T extends SessionDetail, R>({
  api,
  sessionId,
  detail,
  expectedMode,
  setDetail,
  job,
  retry,
  applyRetry,
}: SessionJobOptions<T, R>) {
  const [retrying, setRetrying] = useState(false);
  const [retryFailure, setRetryFailure] = useState<unknown>(null);
  const mountedRef = useMountedRef();
  const active = Boolean(detail && !detail.isMock && isJobActive(job(detail)));

  useEffect(() => {
    if (!active || !sessionId) return;
    let cancelled = false;
    let inFlight = false;
    const timer = window.setInterval(() => {
      if (cancelled || inFlight) return;
      inFlight = true;
      void api
        .getSession(sessionId)
        .then((loaded) => {
          if (cancelled || loaded?.mode !== expectedMode) return;
          setDetail(() => loaded as T);
        })
        .catch(() => undefined)
        .finally(() => {
          inFlight = false;
        });
    }, SESSION_JOB_POLL_MS);
    return () => {
      cancelled = true;
      window.clearInterval(timer);
    };
  }, [active, api, expectedMode, sessionId, setDetail]);

  const handleRetry = useCallback(() => {
    if (!sessionId || retrying) return;
    setRetrying(true);
    setRetryFailure(null);
    void retry(sessionId)
      .then((result) => {
        if (mountedRef.current) setDetail((prev) => (prev ? applyRetry(prev, result) : prev));
      })
      .catch((err: unknown) => {
        if (mountedRef.current) setRetryFailure(err ?? new Error("Retry failed."));
      })
      .finally(() => {
        if (mountedRef.current) setRetrying(false);
      });
  }, [applyRetry, mountedRef, retry, retrying, sessionId, setDetail]);

  return { retrying, retryFailure, handleRetry };
}

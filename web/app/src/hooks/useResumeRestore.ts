import { useEffect, useState } from "react";
import { useApi } from "../api";
import type { RestoreInfo } from "../api/types";

export type ResumeRestore =
  | { status: "none" }
  | { status: "loading" }
  | { status: "ready"; info: RestoreInfo }
  | { status: "error"; message: string };

export const RESUME_UNAVAILABLE = "This session can no longer be resumed. It may have ended or been deleted.";

export function useResumeRestore(sessionId: string | undefined): ResumeRestore {
  const api = useApi();
  const [restore, setRestore] = useState<ResumeRestore>(
    sessionId ? { status: "loading" } : { status: "none" },
  );

  useEffect(() => {
    if (!sessionId) return;
    let cancelled = false;
    setRestore({ status: "loading" });
    api
      .getSession(sessionId)
      .then((detail) => {
        if (cancelled) return;
        setRestore(
          detail?.restore
            ? { status: "ready", info: detail.restore }
            : { status: "error", message: RESUME_UNAVAILABLE },
        );
      })
      .catch(() => {
        if (!cancelled) {
          setRestore({ status: "error", message: "Could not load the session to resume." });
        }
      });
    return () => {
      cancelled = true;
    };
  }, [sessionId, api]);

  return restore;
}

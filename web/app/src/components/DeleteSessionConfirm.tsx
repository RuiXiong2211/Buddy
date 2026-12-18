import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import { useApi } from "../api";

export const IN_PROGRESS_DELETE_REASON =
  "Cannot delete an active in-progress session. End it first.";

export interface DeleteSessionConfirmProps {
  deleting: boolean;
  error: string | null;
  className?: string;
  onConfirm: () => void;
  onCancel: () => void;
}

export function TrashIcon() {
  return (
    <svg
      width="16"
      height="16"
      viewBox="0 0 16 16"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M2.5 4h11" />
      <path d="M6 4V2.75A.75.75 0 0 1 6.75 2h2.5a.75.75 0 0 1 .75.75V4" />
      <path d="M4 4l.65 9.1A1 1 0 0 0 5.65 14h4.7a1 1 0 0 0 1-.9L12 4" />
      <path d="M6.5 7v4" />
      <path d="M9.5 7v4" />
    </svg>
  );
}

export function DeleteSessionConfirm({
  deleting,
  error,
  className,
  onConfirm,
  onCancel,
}: DeleteSessionConfirmProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    containerRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
  }, []);

  return (
    <div
      ref={containerRef}
      className={className ? `confirm ${className}` : "confirm"}
      onKeyDown={(event) => {
        if (event.key === "Escape" && !deleting) {
          onCancel();
        }
      }}
    >
      <span className="grow">
        Delete this session? This removes the transcript, notes and diagram and cannot be undone.
      </span>
      <div className="confirm-actions">
        <button className="btn danger" type="button" disabled={deleting} onClick={onConfirm}>
          {deleting ? "Deleting…" : "Delete"}
        </button>
        <button className="btn" type="button" disabled={deleting} onClick={onCancel}>
          Cancel
        </button>
      </div>
      {error && (
        <div className="confirm-error" role="alert">
          {error}
        </div>
      )}
    </div>
  );
}

export function useDetailSessionDelete(
  sessionId: string | undefined,
  inProgress: boolean,
  returnPath: string,
) {
  const api = useApi();
  const navigate = useNavigate();
  const [confirming, setConfirming] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    setConfirming(false);
    setDeleting(false);
    setError(null);
  }, [sessionId]);

  function openConfirm() {
    if (inProgress || deleting) return;
    setError(null);
    setConfirming(true);
  }

  function cancelConfirm() {
    if (deleting) return;
    setConfirming(false);
    setError(null);
  }

  async function confirmDelete() {
    if (!sessionId || inProgress || deleting) return;
    setDeleting(true);
    setError(null);
    try {
      await api.deleteSession(sessionId);
      if (!mountedRef.current) return;
      navigate(returnPath, { replace: true, state: { deleted: true } });
    } catch (err) {
      if (!mountedRef.current) return;
      setDeleting(false);
      setError(err instanceof Error ? err.message : "Could not delete session.");
    }
  }

  return { confirming, deleting, error, openConfirm, cancelConfirm, confirmDelete };
}

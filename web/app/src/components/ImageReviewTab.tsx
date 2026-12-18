import { useCallback, useEffect, useRef, useState } from "react";
import { useApi, type ImageReviewItem } from "../api";
import { useModels } from "../hooks/useModelsStatus";

export const IMAGE_REVIEW_POLL_MS = 3000;
const MAX_QUESTION_CHARS = 500;
const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = new Set(["image/png", "image/jpeg", "image/webp"]);

export interface ImageReviewTabProps {
  sessionId: string;
  hasDiagramPng: boolean;
}

function statusPillFor(status: ImageReviewItem["status"]): [string, string] {
  if (status === "done") return ["ok", "Done"];
  if (status === "failed") return ["bad", "Failed"];
  if (status === "running") return ["warn", "Running"];
  return ["warn", "Pending"];
}

export function ImageReviewTab({ sessionId, hasDiagramPng }: ImageReviewTabProps) {
  const api = useApi();
  const models = useModels();
  const [reviews, setReviews] = useState<ImageReviewItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [useDiagram, setUseDiagram] = useState(false);
  const [question, setQuestion] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [deleteError, setDeleteError] = useState<string | null>(null);
  const [retryingId, setRetryingId] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const mountedRef = useRef(true);

  const refresh = useCallback(async () => {
    if (!api.listImageReviews) {
      setLoading(false);
      return;
    }
    try {
      const items = await api.listImageReviews(sessionId);
      if (!mountedRef.current) return;
      setReviews(items);
      setLoadError(null);
      setLoading(false);
    } catch (err) {
      if (!mountedRef.current) return;
      setLoading(false);
      setLoadError(err instanceof Error ? err.message : "Could not load image reviews.");
    }
  }, [api, sessionId]);

  useEffect(() => {
    mountedRef.current = true;
    setLoading(true);
    void refresh();
    return () => {
      mountedRef.current = false;
    };
  }, [refresh]);

  const hasActive = reviews.some((item) => item.status === "pending" || item.status === "running");
  const modelsBusy =
    models.status?.state === "loading" ||
    models.status?.state === "unloading" ||
    models.status?.busy_reason === "job_running" ||
    models.status?.busy_reason === "analysis_running";
  const showOfflineNotice = hasActive || submitting || modelsBusy;

  useEffect(() => {
    if (!hasActive || !api.listImageReviews) return;
    const timer = setInterval(() => {
      void refresh();
    }, IMAGE_REVIEW_POLL_MS);
    return () => clearInterval(timer);
  }, [hasActive, api, refresh]);

  function handleFileSelected(file: File | undefined) {
    if (!file) return;
    if (file.type && !ALLOWED_TYPES.has(file.type)) {
      setSubmitError("Choose a PNG, JPEG, or WebP image.");
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setSubmitError("Image must be 10 MB or smaller.");
      return;
    }
    setSubmitError(null);
    setUseDiagram(false);
    setSelectedFile(file);
  }

  async function handleSubmit() {
    if (!api.createImageReview) return;
    if (!useDiagram && !selectedFile) {
      setSubmitError("Choose an image file or use this session's diagram.");
      return;
    }
    if (question.trim().length > MAX_QUESTION_CHARS) {
      setSubmitError(`Question must be ${MAX_QUESTION_CHARS} characters or fewer.`);
      return;
    }
    setSubmitting(true);
    setSubmitError(null);
    try {
      const created = await api.createImageReview(sessionId, {
        file: useDiagram ? undefined : (selectedFile ?? undefined),
        useSessionDiagram: useDiagram,
        question: question.trim(),
      });
      if (!mountedRef.current) return;
      setReviews((prev) => [created, ...prev.filter((item) => item.id !== created.id)]);
      setSelectedFile(null);
      setUseDiagram(false);
      setQuestion("");
      if (fileInputRef.current) fileInputRef.current.value = "";
      void models.refresh();
    } catch (err) {
      if (!mountedRef.current) return;
      setSubmitError(err instanceof Error ? err.message : "Could not submit image review.");
    } finally {
      if (mountedRef.current) setSubmitting(false);
    }
  }

  async function handleRetry(imageId: string) {
    if (!api.retryImageReview || retryingId !== null) return;
    setRetryingId(imageId);
    setSubmitError(null);
    try {
      const updated = await api.retryImageReview(sessionId, imageId);
      if (!mountedRef.current) return;
      setReviews((prev) => prev.map((item) => (item.id === imageId ? updated : item)));
      void models.refresh();
    } catch (err) {
      if (!mountedRef.current) return;
      setSubmitError(err instanceof Error ? err.message : "Could not retry image review.");
    } finally {
      if (mountedRef.current) setRetryingId(null);
    }
  }

  async function handleDelete(imageId: string) {
    if (!api.deleteImageReview || deletingId !== null) return;
    setDeletingId(imageId);
    setDeleteError(null);
    try {
      await api.deleteImageReview(sessionId, imageId);
      if (!mountedRef.current) return;
      setReviews((prev) => prev.filter((item) => item.id !== imageId));
      setConfirmDeleteId(null);
    } catch (err) {
      if (!mountedRef.current) return;
      setDeleteError(err instanceof Error ? err.message : "Could not delete image review.");
    } finally {
      if (mountedRef.current) setDeletingId(null);
    }
  }

  return (
    <section className="stack" style={{ marginTop: 16, gap: 16 }}>
      <div className="card stack">
        <div>
          <h2>Ask about an image</h2>
          <p className="dim">
            Upload a PNG, JPEG, or WebP (max 10 MB) and optionally ask a question. The answer comes
            back as plain text using your session context.
          </p>
        </div>

        <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            aria-label="Choose image file"
            onChange={(event) => handleFileSelected(event.target.files?.[0])}
          />
          {hasDiagramPng && (
            <button
              className="btn"
              type="button"
              aria-pressed={useDiagram}
              onClick={() => {
                setSubmitError(null);
                setSelectedFile(null);
                setUseDiagram(true);
              }}
            >
              Use this session&apos;s diagram
            </button>
          )}
        </div>

        {useDiagram && (
          <p className="dim" style={{ fontSize: "0.8125rem" }}>
            Using the saved diagram from this session.
          </p>
        )}
        {selectedFile && !useDiagram && (
          <p className="dim" style={{ fontSize: "0.8125rem" }}>
            Selected: {selectedFile.name}
          </p>
        )}

        <label className="stack" style={{ gap: 6 }}>
          <span className="dim" style={{ fontSize: "0.8125rem" }}>
            Optional question ({question.length}/{MAX_QUESTION_CHARS})
          </span>
          <textarea
            rows={2}
            maxLength={MAX_QUESTION_CHARS}
            placeholder="Ask something specific about this image (optional)"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
          />
        </label>

        {submitError && (
          <div className="banner bad" role="alert" style={{ marginBottom: 0 }}>
            <div className="grow">{submitError}</div>
          </div>
        )}

        <div className="row" style={{ gap: 12, flexWrap: "wrap" }}>
          <button
            className="btn primary"
            type="button"
            disabled={submitting || (!selectedFile && !useDiagram)}
            onClick={() => void handleSubmit()}
          >
            {submitting ? "Submitting…" : "Review image"}
          </button>
          <span className="faint" style={{ fontSize: "0.8125rem" }}>
            {showOfflineNotice
              ? "The assistant is offline for about a minute while the vision model loads."
              : "Images are reviewed locally using the vision model."}
          </span>
        </div>
      </div>

      <div className="card stack">
        <h2>Image reviews</h2>
        {loadError ? (
          <div className="banner bad" role="alert" style={{ marginBottom: 0 }}>
            <div className="grow">{loadError}</div>
            <button className="btn" type="button" onClick={() => void refresh()}>
              Retry
            </button>
          </div>
        ) : loading ? (
          <p className="dim">Loading image reviews…</p>
        ) : reviews.length === 0 ? (
          <p className="dim">No image reviews yet.</p>
        ) : (
          <div className="stack" style={{ gap: 14 }}>
            {reviews.map((item) => {
              const [pillTone, pillLabel] = statusPillFor(item.status);
              const isConfirming = confirmDeleteId === item.id;
              return (
                <article
                  key={item.id}
                  className="card flat stack"
                  style={{ gap: 10 }}
                  data-testid={`image-review-${item.id}`}
                >
                  <div className="row" style={{ gap: 12, alignItems: "flex-start" }}>
                    <img
                      src={item.image_url}
                      alt={item.filename}
                      style={{
                        width: 96,
                        height: 96,
                        objectFit: "cover",
                        borderRadius: 8,
                        flexShrink: 0,
                      }}
                    />
                    <div className="grow stack" style={{ gap: 6 }}>
                      <div className="row" style={{ gap: 8 }}>
                        <strong>{item.filename}</strong>
                        <span className={`pill ${pillTone} plain`}>{pillLabel}</span>
                      </div>
                      {item.question && (
                        <p className="dim" style={{ margin: 0 }}>
                          {item.question}
                        </p>
                      )}
                      {(item.status === "pending" || item.status === "running") && (
                        <p className="faint" style={{ margin: 0, fontSize: "0.8125rem" }}>
                          The assistant is offline for about a minute while the vision model loads.
                        </p>
                      )}
                      {item.status === "failed" && (
                        <div className="row" style={{ gap: 8 }}>
                          <span className="dim" style={{ fontSize: "0.875rem" }}>
                            {item.error || "Image review failed."}
                          </span>
                          <button
                            className="btn"
                            type="button"
                            disabled={retryingId !== null}
                            onClick={() => void handleRetry(item.id)}
                          >
                            {retryingId === item.id ? "Retrying…" : "Retry"}
                          </button>
                        </div>
                      )}
                      {item.status === "done" && item.text && (
                        <div className="answer" style={{ whiteSpace: "pre-wrap" }}>
                          {item.text}
                        </div>
                      )}
                    </div>
                    <button
                      className="btn danger"
                      type="button"
                      disabled={deletingId !== null}
                      onClick={() => {
                        setDeleteError(null);
                        setConfirmDeleteId((cur) => (cur === item.id ? null : item.id));
                      }}
                    >
                      Delete
                    </button>
                  </div>
                  {isConfirming && (
                    <div className="confirm">
                      <span className="grow">
                        Delete this image review? This cannot be undone.
                      </span>
                      {deleteError && (
                        <span className="pill bad plain" role="alert">
                          {deleteError}
                        </span>
                      )}
                      <div className="confirm-actions">
                        <button
                          className="btn danger"
                          type="button"
                          disabled={deletingId === item.id}
                          onClick={() => void handleDelete(item.id)}
                        >
                          {deletingId === item.id ? "Deleting…" : "Confirm delete"}
                        </button>
                        <button
                          className="btn"
                          type="button"
                          disabled={deletingId === item.id}
                          onClick={() => {
                            setConfirmDeleteId(null);
                            setDeleteError(null);
                          }}
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}
                </article>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}

import { useModels } from "../hooks/useModelsStatus";

export function formatUnloadCountdown(seconds: number | null): string | null {
  if (seconds === null || !Number.isFinite(seconds)) return null;
  const mins = Math.max(1, Math.ceil(seconds / 60));
  return `unloads in ${mins} min`;
}

export function ModelsChip() {
  const { status, busy, loadModels, unloadModels } = useModels();
  if (!status) return null;

  const { state, unload_in_s, busy_reason } = status;
  const analysisRunning = busy_reason === "analysis_running";
  const label = analysisRunning
    ? "Image analysis running"
    : state === "loaded"
      ? "Loaded"
      : state === "loading"
        ? "Loading…"
        : state === "unloading"
          ? "Unloading…"
          : "Unloaded";

  const dotTone = analysisRunning
    ? "warn"
    : state === "loaded"
      ? "ok"
      : state === "loading" || state === "unloading"
        ? "warn"
        : "off";

  const countdown =
    state === "loaded" && !analysisRunning ? formatUnloadCountdown(unload_in_s) : null;
  const unloadBlocked = state === "loaded" && Boolean(busy_reason);
  const loadBlocked = state === "unloaded" && analysisRunning;
  const actionTitle = analysisRunning
    ? "Image analysis is running; models will reload automatically when it finishes"
    : busy_reason === "session_active"
      ? "Cannot unload while a session is active"
      : busy_reason === "job_running"
        ? "Cannot unload while a job is running"
        : undefined;

  const isTransitioning = state === "loading" || state === "unloading";
  const buttonLabel =
    state === "unloaded"
      ? "Load"
      : state === "loaded"
        ? "Unload"
        : state === "loading"
          ? "Loading…"
          : "Unloading…";

  return (
    <div className="models-chip" data-testid="models-chip" data-state={state}>
      <span className={`models-chip-dot ${dotTone}`} aria-hidden="true" />
      <span className="models-chip-label">{label}</span>
      {countdown && <span className="models-chip-countdown dim">{countdown}</span>}
      <button
        type="button"
        className="btn models-chip-btn"
        disabled={busy || isTransitioning || unloadBlocked || loadBlocked}
        title={actionTitle}
        aria-label={
          state === "unloaded"
            ? "Load models"
            : state === "loaded"
              ? "Unload models"
              : label
        }
        onClick={() => {
          if (state === "unloaded" && !analysisRunning) {
            void loadModels();
          } else if (state === "loaded") {
            void unloadModels();
          }
        }}
      >
        {buttonLabel}
      </button>
    </div>
  );
}

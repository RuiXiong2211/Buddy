import { useEffect, useRef } from "react";
import { useModels } from "../hooks/useModelsStatus";

export function useModelsLoadedRetry(waiting: boolean, onRetry: () => void): void {
  const { status } = useModels();
  const retriedRef = useRef(false);
  const onRetryRef = useRef(onRetry);
  onRetryRef.current = onRetry;

  useEffect(() => {
    if (!waiting) return;
    if (status?.state === "loaded" && !retriedRef.current) {
      retriedRef.current = true;
      onRetryRef.current();
    }
  }, [waiting, status?.state]);
}

export function InlineLoadModelsButton() {
  const models = useModels();
  const state = models.status?.state ?? "unloaded";
  const analysisRunning = models.status?.busy_reason === "analysis_running";

  if (state === "loaded" && !analysisRunning) {
    return null;
  }

  if (state === "loading") {
    return (
      <span className="dim" data-testid="inline-load-progress">
        Loading models… ({models.loadingElapsedS} s elapsed)
      </span>
    );
  }

  if (state === "unloading") {
    return (
      <span className="dim" data-testid="inline-load-progress">
        Unloading models…
      </span>
    );
  }

  return (
    <span className="row" style={{ gap: 8 }}>
      <button
        type="button"
        className="btn primary"
        disabled={models.busy || analysisRunning}
        title={
          analysisRunning
            ? "Image analysis is running; models will reload automatically when it finishes"
            : undefined
        }
        onClick={() => void models.loadModels()}
      >
        Load models
      </button>
      {models.actionError?.code === "insufficient_memory" && (
        <button
          type="button"
          className="btn"
          disabled={models.busy}
          onClick={() => void models.loadModels({ force: true })}
        >
          Load anyway
        </button>
      )}
      {models.actionError && (
        <span role="alert" style={{ fontSize: "0.875rem" }}>
          {models.actionError.message}
        </span>
      )}
    </span>
  );
}

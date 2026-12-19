import type { SystemHealth } from "../../api";
import type { ModelsContextValue } from "../../hooks/useModelsStatus";
import { copyText } from "../../utils/format";
import type { Readiness } from "./readiness";

const LOW_POWER_COMMAND = "sudo pmset -c lowpowermode 0";

interface HomeBannersProps {
  health: SystemHealth;
  readiness: Readiness;
  models: ModelsContextValue;
  onRetry: () => void;
  onToast: (message: string) => void;
}

export function HomeBanners({ health, readiness, models, onRetry, onToast }: HomeBannersProps) {
  const { analysisRunning, modelsState } = readiness;
  const showModels =
    health.databaseRunning && (analysisRunning || (modelsState && modelsState !== "loaded"));
  return (
    <div className="home-banners">
      {health.lowPowerMode && (
        <div className="banner bad" role="alert">
          <div className="grow">
            <b>Low Power Mode is on.</b> Replies will be too slow for a conversation. Turn it off
            while plugged in: <code>{LOW_POWER_COMMAND}</code>
          </div>
          <button
            className="btn"
            type="button"
            onClick={() => {
              void copyText(LOW_POWER_COMMAND).then((ok) =>
                onToast(ok ? "Copied" : "Select the text and copy it"),
              );
            }}
          >
            Copy command
          </button>
        </div>
      )}
      {!health.databaseRunning && (
        <div className="banner bad" role="alert">
          <div className="grow">
            <b>The local server is not reachable.</b> Sessions cannot be saved or started until it
            is running. Start the server, then press Retry.
          </div>
          <button className="btn" type="button" onClick={onRetry}>
            Retry
          </button>
        </div>
      )}
      {showModels && <ModelsBanner readiness={readiness} models={models} />}
    </div>
  );
}

function ModelsBannerText({ readiness, models }: { readiness: Readiness; models: ModelsContextValue }) {
  if (readiness.analysisRunning) {
    return (
      <>
        <b>Image analysis running.</b> Speech models will reload automatically when it finishes.
      </>
    );
  }
  if (readiness.modelsState === "loading") {
    return (
      <>
        <b>Loading models…</b> ({models.loadingElapsedS} s elapsed). Cold load takes about a
        minute.
      </>
    );
  }
  if (readiness.modelsState === "unloading") {
    return (
      <>
        <b>Unloading models…</b> Releasing GPU memory.
      </>
    );
  }
  const lastError = models.status?.last_error;
  return (
    <>
      <b>Models are unloaded.</b> Load them before starting a session (~22 GB, about a minute).
      {lastError ? ` Last error: ${lastError}` : ""}
    </>
  );
}

function ModelsBanner({ readiness, models }: { readiness: Readiness; models: ModelsContextValue }) {
  const canLoad = readiness.modelsState === "unloaded" && !readiness.analysisRunning;
  return (
    <div className="banner warn" role="status" data-testid="models-banner">
      <div className="grow">
        <ModelsBannerText readiness={readiness} models={models} />
        {models.actionError && (
          <div className="home-banner-error" role="alert">
            {models.actionError.message}
          </div>
        )}
      </div>
      {canLoad && (
        <div className="row gap-8">
          <button
            className="btn primary"
            type="button"
            disabled={models.busy}
            onClick={() => void models.loadModels()}
          >
            {models.status?.last_error ? "Retry load" : "Load models"}
          </button>
          {models.actionError?.code === "insufficient_memory" && (
            <button
              className="btn"
              type="button"
              disabled={models.busy}
              onClick={() => void models.loadModels({ force: true })}
            >
              Load anyway
            </button>
          )}
        </div>
      )}
    </div>
  );
}

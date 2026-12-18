import type { DiagramAnalysis, Scorecard, WrittenEvaluation } from "../api";

type JobStatus =
  | Scorecard["status"]
  | WrittenEvaluation["status"]
  | DiagramAnalysis["status"]
  | undefined;

export interface ScoringStatusBannerProps {
  status: JobStatus;
  analysisStatus?: JobStatus;
  error?: string | null;
  retryError?: string | null;
  retrying?: boolean;
  onRetry?: () => void;
  targetTabLabel: string;
  isTargetTabActive: boolean;
  onOpenTargetTab: () => void;
}

function isRunning(status: JobStatus): boolean {
  return status === "pending" || status === "running";
}

export function ScoringStatusBanner({
  status,
  analysisStatus,
  error,
  retryError,
  retrying = false,
  onRetry,
  targetTabLabel,
  isTargetTabActive,
  onOpenTargetTab,
}: ScoringStatusBannerProps) {
  if (isTargetTabActive) {
    return null;
  }

  if (isRunning(status) || isRunning(analysisStatus)) {
    return (
      <div
        className="banner warn"
        role="status"
        data-testid="scoring-status-banner"
        style={{ marginTop: 14, marginBottom: 0 }}
      >
        <div className="grow">Scoring in progress, about a minute</div>
        {!isTargetTabActive && (
          <button className="btn" type="button" onClick={onOpenTargetTab}>
            View {targetTabLabel}
          </button>
        )}
      </div>
    );
  }

  if (status === "failed") {
    return (
      <div
        className="banner bad"
        role="alert"
        data-testid="scoring-status-banner"
        style={{ marginTop: 14, marginBottom: 0 }}
      >
        <div className="grow">{retryError || error || "Scoring failed."}</div>
        {onRetry && (
          <button className="btn" type="button" disabled={retrying} onClick={onRetry}>
            {retrying ? "Retrying…" : "Retry"}
          </button>
        )}
        {!isTargetTabActive && (
          <button className="btn" type="button" onClick={onOpenTargetTab}>
            View {targetTabLabel}
          </button>
        )}
      </div>
    );
  }

  return null;
}

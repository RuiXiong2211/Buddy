import type { ReactNode } from "react";
import type { ToastmastersDetail } from "../../api";
import { TOASTMASTERS_PRESETS } from "../../audio/chimes";
import { DeliveryReportPanel } from "../DeliveryReportPanel";
import { SpeechTrack } from "../live/ToastmastersPanels";
import { PersonaAvatar } from "../PersonaAvatar";
import { EvaluationCards, EvaluationStatus } from "../WrittenEvaluationPanel";
import { TryAgainLink } from "./PractiseLinks";
import "../../styles/review.css";

interface SpeechOverviewProps {
  detail: ToastmastersDetail;
  player: ReactNode;
  onRetry: () => void;
  retrying: boolean;
  retryError: string | null;
}

export function SpeechOverview({
  detail,
  player,
  onRetry,
  retrying,
  retryError,
}: SpeechOverviewProps) {
  const { metrics, preset, writtenEvaluation: evaluation } = detail;
  const evaluated = evaluation?.status === "done";
  const tryAgain = detail.session.resumable ? null : <TryAgainLink detail={detail} />;

  return (
    <section className="ov stack" data-testid="speech-overview">
      {evaluated ? (
        <div className="card ov-verdict">
          <PersonaAvatar persona="neutral" size={72} decorative />
          <div className="ov-verdict-text">
            <h2>Focus next time</h2>
            <p className="ov-lead">{evaluation.focus_next}</p>
            <p className="dim">{evaluation.summary}</p>
          </div>
          {tryAgain}
        </div>
      ) : (
        <>
          <EvaluationStatus
            evaluation={evaluation}
            onRetry={onRetry}
            retrying={retrying}
            retryError={retryError}
          />
          {tryAgain && <div>{tryAgain}</div>}
        </>
      )}

      {player}

      <DeliveryReportPanel
        metrics={metrics}
        track={
          metrics && preset ? (
            <SpeechTrack
              cfg={TOASTMASTERS_PRESETS[preset]}
              elapsedSeconds={metrics.duration_s}
            />
          ) : null
        }
      />

      {evaluated && <EvaluationCards evaluation={evaluation} />}
    </section>
  );
}

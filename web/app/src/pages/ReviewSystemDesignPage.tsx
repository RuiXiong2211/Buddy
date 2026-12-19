import { useEffect, useState } from "react";
import { useParams, useSearchParams } from "react-router-dom";
import { useApi, type SystemDesignDetail, type SystemDesignTurn } from "../api";
import { AudioPlayer, type SeekMarker } from "../components/AudioPlayer";
import { DiagramAnalysisCard, useDiagramAnalysisPolling } from "../components/DiagramAnalysisCard";
import { HighlightText } from "../components/HighlightText";
import { ImageReviewSection } from "../components/ImageReviewSection";
import { ImageReviewTab } from "../components/ImageReviewTab";
import { ExampleScorecard } from "../components/review/ExamplePanels";
import {
  ReviewFallback,
  ReviewHeader,
  ReviewTabs,
  resolveTab,
  type ReviewTab,
} from "../components/review/ReviewChrome";
import { TranscriptCard } from "../components/review/TranscriptCard";
import { ReviewChatPanel } from "../components/ReviewChatPanel";
import { ReviewOverview } from "../components/ReviewOverview";
import { ReviewWorkSection } from "../components/ReviewWorkSection";
import { ScorecardPanel, useScorecardPolling } from "../components/ScorecardPanel";
import { ScoringStatusBanner } from "../components/ScoringStatusBanner";
import { SessionAudioPlayer, hasPlayableAudio } from "../components/SessionAudioPlayer";
import { useMountedRef } from "../hooks/useMountedRef";
import { useReviewSession, useReviewTranscript } from "../hooks/useReviewSession";
import { turnMarkers } from "../hooks/useTranscriptAudio";
import { defaultWorkspaceStore } from "../store/workspace-store";

type DetailTab = "overview" | "transcript" | "chat" | "scorecard" | "work" | "image";

const MOCK_TABS: Array<ReviewTab<DetailTab>> = [
  { id: "transcript", label: "Transcript" },
  { id: "scorecard", label: "Scorecard" },
  { id: "work", label: "Notes and diagram" },
  { id: "image", label: "Image review" },
];

const REAL_TABS: Array<ReviewTab<DetailTab>> = [
  { id: "overview", label: "Overview" },
  { id: "transcript", label: "Transcript" },
  { id: "chat", label: "Chat" },
  { id: "scorecard", label: "Scorecard" },
  { id: "work", label: "Notes and diagram" },
  { id: "image", label: "Image review" },
];

const BACK = { to: "/review/system-design", label: "All system design sessions" };

function useSavedWorkspace(id: string, isMock: boolean) {
  const [saved, setSaved] = useState<{ diagram: unknown; notes: string | null } | null>(null);
  const mountedRef = useMountedRef();
  useEffect(() => {
    setSaved(null);
    if (!isMock) return;
    void defaultWorkspaceStore.load(id).then((workspace) => {
      if (mountedRef.current && workspace) {
        setSaved({ diagram: workspace.diagram, notes: workspace.notes || null });
      }
    });
  }, [id, isMock, mountedRef]);
  return saved;
}

function interruptMarkers(turns: SystemDesignTurn[]): SeekMarker[] {
  return turns
    .filter((turn) => turn.cut !== undefined)
    .map((turn) => ({ atSeconds: turn.at + (turn.cut ?? 0), kind: "cut" }));
}

export function ReviewSystemDesignPage() {
  const api = useApi();
  const { id = "" } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();
  const { detail, setDetail, loadError, reload } = useReviewSession<SystemDesignDetail>(
    api,
    id,
    "system_design",
  );
  const [query, setQuery] = useState("");
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false);

  const isMock = Boolean(detail?.isMock);
  const tabs = isMock ? MOCK_TABS : REAL_TABS;
  const turnParam = searchParams.get("turn");
  const activeTab = detail
    ? resolveTab(tabs, searchParams.get("tab"), isMock || turnParam ? "transcript" : "overview")
    : null;
  const transcript = useReviewTranscript(detail, searchParams, activeTab);
  const diagramPolling = useDiagramAnalysisPolling(api, id, detail, "system_design", setDetail);
  const scorecardPolling = useScorecardPolling(api, id, detail, setDetail);
  const saved = useSavedWorkspace(id, isMock);

  if (!detail || !activeTab) {
    return <ReviewFallback back={BACK} loadError={loadError} onRetry={reload} />;
  }

  const openTab = (tab: DetailTab) => setSearchParams({ tab });
  const showTurn = (turnNumber: number) => {
    setQuery("");
    transcript.setHighlightedTurn(turnNumber);
    openTab("transcript");
  };
  const sessionPlayer = (
    <SessionAudioPlayer
      ref={transcript.audio.playerRef}
      audio={detail.audio}
      markers={turnMarkers(detail.turns)}
      onPosition={transcript.audio.onPosition}
    />
  );

  return (
    <main className="wrap">
      <ReviewHeader
        detail={detail}
        back={BACK}
        eyebrow="System design interview"
        personaRole="Interviewer"
      >
        <span>{detail.dateLabel}</span>
        <span className="mono">Active time {detail.session.dur}</span>
        <span>
          {detail.turnCount} {detail.turnCount === 1 ? "turn" : "turns"}
        </span>
      </ReviewHeader>

      {!isMock && (
        <ScoringStatusBanner
          status={detail.scorecard?.status}
          analysisStatus={detail.diagramAnalysis?.status}
          error={detail.scorecard?.error}
          retryError={scorecardPolling.retryError}
          retrying={scorecardPolling.retrying}
          onRetry={scorecardPolling.handleRetry}
          targetTabLabel="Scorecard"
          isTargetTabActive={activeTab === "scorecard" || activeTab === "overview"}
          onOpenTargetTab={() => openTab("scorecard")}
        />
      )}

      <ReviewTabs tabs={tabs} active={activeTab} onSelect={openTab} />

      {activeTab === "overview" && !isMock && (
        <>
          {hasPlayableAudio(detail.audio) && sessionPlayer}
          <ReviewOverview
            detail={detail}
            canSeek={(n) => {
              const turn = detail.turns[n - 1];
              return Boolean(turn) && transcript.audio.isSeekable(turn);
            }}
            onSeekTurn={(n) => transcript.audio.playTurn(detail.turns[n - 1])}
            onRetry={scorecardPolling.handleRetry}
            retrying={scorecardPolling.retrying}
            retryError={scorecardPolling.retryError}
            onSelectTurn={showTurn}
          />
        </>
      )}

      {activeTab === "transcript" && (
        <>
          {isMock ? (
            <AudioPlayer
              totalSeconds={detail.session.durationSeconds}
              positionSeconds={pos}
              playing={playing}
              markers={interruptMarkers(detail.turns)}
              legend={[{ color: "var(--bad)", label: "Where you interrupted the agent" }]}
              onSeek={setPos}
              onTogglePlay={() => setPlaying((prev) => !prev)}
            />
          ) : (
            sessionPlayer
          )}
          <TranscriptCard
            turns={detail.turns}
            persona={detail.session.persona}
            query={query}
            onQueryChange={setQuery}
            matches={(turn, needle) => turn.text.toLowerCase().includes(needle)}
            renderBody={(turn) => <HighlightText text={turn.text} query={query} />}
            transcript={transcript}
            showTurnNumber
            mock={isMock ? { pos, seek: setPos } : undefined}
          />
        </>
      )}

      {activeTab === "chat" && !isMock && <ReviewChatPanel sessionId={detail.session.id} />}

      {activeTab === "scorecard" &&
        (isMock ? (
          <ExampleScorecard detail={detail} />
        ) : (
          <ScorecardPanel
            scorecard={detail.scorecard}
            onRetry={scorecardPolling.handleRetry}
            onSelectTurn={showTurn}
            retrying={scorecardPolling.retrying}
            retryError={scorecardPolling.retryError}
          />
        ))}

      {activeTab === "work" && (
        <ReviewWorkSection
          notes={(isMock && saved?.notes) || detail.notes}
          diagramSnapshot={(isMock && saved?.diagram) || detail.diagramSnapshot}
          diagramPngUrl={detail.hasDiagramPng ? detail.diagramPngUrl : null}
          isMock={isMock}
        />
      )}

      {activeTab === "image" &&
        (isMock ? (
          <div className="review-section">
            <ImageReviewSection
              sessionId={detail.session.id}
              allowSessionDiagram
              defaultQuestion="Is this design clear enough to explain in two minutes? What would you change?"
              subtitle="Add the saved diagram, a slide, or a page of notes and ask a question about it. The answer comes back as text."
            />
          </div>
        ) : (
          <ImageReviewTab
            sessionId={detail.session.id}
            hasDiagramPng={Boolean(detail.hasDiagramPng)}
          />
        ))}

      {!isMock && (
        <DiagramAnalysisCard
          analysis={detail.diagramAnalysis}
          onRetry={diagramPolling.handleRetry}
          retrying={diagramPolling.retrying}
          retryError={diagramPolling.retryError}
        />
      )}
    </main>
  );
}

import { useState } from "react";
import { useParams, useSearchParams } from "react-router-dom";
import {
  useApi,
  type ToastmastersDetail,
  type ToastmastersSegment,
  type ToastmastersTurn,
} from "../api";
import { AudioPlayer, type SeekMarker } from "../components/AudioPlayer";
import { DiagramAnalysisCard, useDiagramAnalysisPolling } from "../components/DiagramAnalysisCard";
import { HighlightText } from "../components/HighlightText";
import { ImageReviewSection } from "../components/ImageReviewSection";
import { ImageReviewTab } from "../components/ImageReviewTab";
import { ExampleDeliveryReport, ExampleWrittenEvaluation } from "../components/review/ExamplePanels";
import {
  ReviewFallback,
  ReviewHeader,
  ReviewTabs,
  resolveTab,
  type ReviewTab,
} from "../components/review/ReviewChrome";
import { SpeechOverview } from "../components/review/SpeechOverview";
import { TranscriptCard } from "../components/review/TranscriptCard";
import { ReviewChatPanel } from "../components/ReviewChatPanel";
import { ReviewWorkSection } from "../components/ReviewWorkSection";
import { ScoringStatusBanner } from "../components/ScoringStatusBanner";
import { SessionAudioPlayer, hasPlayableAudio } from "../components/SessionAudioPlayer";
import { useWrittenEvalPolling } from "../components/WrittenEvaluationPanel";
import { useReviewSession, useReviewTranscript } from "../hooks/useReviewSession";
import { turnMarkers } from "../hooks/useTranscriptAudio";

type DetailTab = "overview" | "transcript" | "chat" | "report" | "summary" | "work" | "image";

const MOCK_TABS: Array<ReviewTab<DetailTab>> = [
  { id: "transcript", label: "Transcript" },
  { id: "report", label: "Delivery report" },
  { id: "summary", label: "Written evaluation" },
  { id: "image", label: "Image review" },
];

const REAL_TABS: Array<ReviewTab<DetailTab>> = [
  { id: "overview", label: "Overview" },
  { id: "transcript", label: "Transcript" },
  { id: "work", label: "Notes and diagram" },
  { id: "chat", label: "Chat" },
  { id: "image", label: "Image review" },
];

const BACK = { to: "/review/toastmasters", label: "All Toastmasters sessions" };

const SEGMENT_CLASSES: Partial<Record<ToastmastersSegment[0], string>> = { f: "filler", r: "rest" };

function plainTurnText(turn: ToastmastersTurn): string {
  return turn.segs
    .map((seg) => (seg[0] === "g" ? "" : seg[1]))
    .join(" ")
    .toLowerCase();
}

function hasWork(detail: ToastmastersDetail): boolean {
  return Boolean(detail.notes?.trim() || detail.diagramSnapshot || detail.hasDiagramPng);
}

function tabsFor(detail: ToastmastersDetail | null): Array<ReviewTab<DetailTab>> {
  if (detail?.isMock) return MOCK_TABS;
  return REAL_TABS.filter((tab) => tab.id !== "work" || (detail && hasWork(detail)));
}

function exampleMarkers(detail: ToastmastersDetail): SeekMarker[] {
  return [
    ...detail.pauses
      .filter((pause) => pause.kind === "long")
      .map((pause) => ({ atSeconds: pause.atSeconds, kind: "pause" as const })),
    ...detail.turns
      .filter((turn) => turn.cut !== undefined)
      .map((turn) => ({ atSeconds: turn.at + (turn.cut ?? 0), kind: "cut" as const })),
  ];
}

function Segment({ seg, query }: { seg: ToastmastersSegment; query: string }) {
  if (seg[0] === "g") {
    return <span className={seg[1] >= 1500 ? "gap long" : "gap"}>[{(seg[1] / 1000).toFixed(1)} s]</span>;
  }
  const text = <HighlightText text={seg[1]} query={query} />;
  const cls = SEGMENT_CLASSES[seg[0]];
  return cls ? <span className={cls}>{text}</span> : text;
}

function TurnSegments({ turn, query }: { turn: ToastmastersTurn; query: string }) {
  return turn.segs.map((seg, index) => (
    <span key={index}>
      {index > 0 ? " " : ""}
      <Segment seg={seg} query={query} />
    </span>
  ));
}

export function ReviewToastmastersPage() {
  const api = useApi();
  const { id = "" } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();
  const { detail, setDetail, loadError, reload } = useReviewSession<ToastmastersDetail>(
    api,
    id,
    "toastmasters",
  );
  const [query, setQuery] = useState("");
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false);

  const tabs = tabsFor(detail);
  const opensTranscript = Boolean(detail?.isMock || searchParams.get("turn"));
  const activeTab = detail
    ? resolveTab(tabs, searchParams.get("tab"), opensTranscript ? "transcript" : "overview")
    : null;
  const transcript = useReviewTranscript(detail, searchParams, activeTab);
  const diagramPolling = useDiagramAnalysisPolling(api, id, detail, "toastmasters", setDetail);
  const writtenEvalPolling = useWrittenEvalPolling(api, id, detail, setDetail);

  if (!detail || !activeTab) {
    return <ReviewFallback back={BACK} loadError={loadError} onRetry={reload} />;
  }

  const isMock = Boolean(detail.isMock);
  const openTab = (tab: DetailTab) => setSearchParams({ tab });
  const playExampleFrom = (seconds: number) => {
    setPos(seconds);
    setPlaying(true);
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
        eyebrow="Toastmasters speech"
        personaRole="Evaluator"
      >
        <span>{detail.dateLabel}</span>
        <span className="mono">Active time {detail.session.dur}</span>
        <span>{detail.presetLabel}</span>
      </ReviewHeader>

      {!isMock && (
        <ScoringStatusBanner
          status={detail.writtenEvaluation?.status}
          analysisStatus={detail.diagramAnalysis?.status}
          error={detail.writtenEvaluation?.error}
          retryError={writtenEvalPolling.retryError}
          retrying={writtenEvalPolling.retrying}
          onRetry={writtenEvalPolling.handleRetry}
          targetTabLabel="Overview"
          isTargetTabActive={activeTab === "overview"}
          onOpenTargetTab={() => openTab("overview")}
        />
      )}

      <ReviewTabs tabs={tabs} active={activeTab} onSelect={openTab} />

      {isMock && (activeTab === "transcript" || activeTab === "report") && (
        <AudioPlayer
          totalSeconds={detail.session.durationSeconds}
          positionSeconds={pos}
          playing={playing}
          markers={exampleMarkers(detail)}
          legend={[
            { color: "var(--warn)", label: "Long pause" },
            { color: "var(--bad)", label: "Where you interrupted the agent" },
          ]}
          onSeek={setPos}
          onTogglePlay={() => setPlaying((prev) => !prev)}
        />
      )}

      {!isMock && activeTab === "overview" && (
        <SpeechOverview
          detail={detail}
          player={hasPlayableAudio(detail.audio) && sessionPlayer}
          onRetry={writtenEvalPolling.handleRetry}
          retrying={writtenEvalPolling.retrying}
          retryError={writtenEvalPolling.retryError}
        />
      )}

      {!isMock && activeTab === "transcript" && sessionPlayer}

      {activeTab === "transcript" && (
        <TranscriptCard
          turns={detail.turns}
          persona={detail.session.persona}
          query={query}
          onQueryChange={setQuery}
          matches={(turn, needle) => plainTurnText(turn).includes(needle)}
          renderBody={(turn) => <TurnSegments turn={turn} query={query} />}
          transcript={transcript}
          mock={isMock ? { pos, seek: setPos } : undefined}
        />
      )}

      {activeTab === "chat" && !isMock && (
        <ReviewChatPanel sessionId={detail.session.id} mode="toastmasters" />
      )}

      {activeTab === "report" && (
        <ExampleDeliveryReport detail={detail} onPlayFrom={playExampleFrom} />
      )}

      {activeTab === "summary" && <ExampleWrittenEvaluation detail={detail} />}

      {activeTab === "work" && !isMock && (
        <ReviewWorkSection
          notes={detail.notes ?? ""}
          diagramSnapshot={detail.diagramSnapshot ?? null}
          diagramPngUrl={detail.hasDiagramPng ? detail.diagramPngUrl : null}
        />
      )}

      {activeTab === "image" &&
        (isMock ? (
          <div className="review-section">
            <ImageReviewSection
              sessionId={detail.session.id}
              allowSessionDiagram={false}
              defaultQuestion="Is this system diagram clear enough to explain in two minutes? What would you change?"
              subtitle="Add a slide, a diagram, or a page of notes and ask a question about it. The answer comes back as text."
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

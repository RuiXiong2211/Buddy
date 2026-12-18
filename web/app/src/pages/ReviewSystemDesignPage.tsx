import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import {
  isSessionInProgress,
  personaLabel,
  useApi,
  type SessionAudio,
  type SystemDesignDetail,
} from "../api";
import { ResumeSessionLink } from "../components/ResumeSessionLink";
import { AudioPlayer, type SeekMarker } from "../components/AudioPlayer";
import {
  DeleteSessionConfirm,
  IN_PROGRESS_DELETE_REASON,
  useDetailSessionDelete,
} from "../components/DeleteSessionConfirm";
import {
  DiagramAnalysisCard,
  useDiagramAnalysisPolling,
} from "../components/DiagramAnalysisCard";
import { HighlightText } from "../components/HighlightText";
import { ImageReviewSection } from "../components/ImageReviewSection";
import { ImageReviewTab } from "../components/ImageReviewTab";
import { PersonaAvatar } from "../components/PersonaAvatar";
import { SessionAudioPlayer, TurnSeekButton, hasPlayableAudio } from "../components/SessionAudioPlayer";
import { ReviewOverview } from "../components/ReviewOverview";
import { ReviewChatPanel } from "../components/ReviewChatPanel";
import { ReviewWorkSection } from "../components/ReviewWorkSection";
import { ScorecardPanel, useScorecardPolling } from "../components/ScorecardPanel";
import { ScoringStatusBanner } from "../components/ScoringStatusBanner";
import { turnMarkers, useAudioStatusPolling, useTranscriptAudio } from "../hooks/useTranscriptAudio";
import { defaultWorkspaceStore } from "../store/workspace-store";
import { formatClock } from "../utils/format";

type DetailTab = "overview" | "transcript" | "chat" | "scorecard" | "work" | "image";

const MOCK_TABS: Array<{ id: DetailTab; label: string }> = [
  { id: "transcript", label: "Transcript" },
  { id: "scorecard", label: "Scorecard" },
  { id: "work", label: "Notes and diagram" },
  { id: "image", label: "Image review" },
];

const REAL_TABS: Array<{ id: DetailTab; label: string }> = [
  { id: "overview", label: "Overview" },
  { id: "transcript", label: "Transcript" },
  { id: "chat", label: "Chat" },
  { id: "scorecard", label: "Scorecard" },
  { id: "work", label: "Notes and diagram" },
  { id: "image", label: "Image review" },
];

export function ReviewSystemDesignPage() {
  const api = useApi();
  const { id = "" } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();

  const [detail, setDetail] = useState<SystemDesignDetail | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [savedDiagram, setSavedDiagram] = useState<unknown | null>(null);
  const [savedNotes, setSavedNotes] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [highlightedTurn, setHighlightedTurn] = useState<number | null>(null);
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false);

  const mountedRef = useRef(true);
  const turnRowRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const tablistRef = useRef<HTMLElement | null>(null);
  const prevTabRef = useRef<string | null>(null);
  const inProgress = detail ? isSessionInProgress(detail.session.status) : false;
  const sessionDelete = useDetailSessionDelete(
    detail?.session.id,
    inProgress,
    "/review/system-design",
  );
  const diagramPolling = useDiagramAnalysisPolling(api, id, detail, "system_design", setDetail);
  const scorecardPolling = useScorecardPolling(api, id, detail, setDetail);
  const transcriptAudio = useTranscriptAudio(
    detail?.turns ?? [],
    !detail?.isMock && hasPlayableAudio(detail?.audio),
  );
  const applyAudio = useCallback(
    (next: SessionAudio) => setDetail((prev) => (prev ? { ...prev, audio: next } : prev)),
    [],
  );
  useAudioStatusPolling(api, id, detail?.audio, applyAudio);
  const tabParam = searchParams.get("tab");
  const { resetActive } = transcriptAudio;
  useEffect(() => {
    resetActive();
  }, [tabParam, resetActive]);

  const loadSession = useCallback(() => {
    setDetail(null);
    setLoadError(null);
    setSavedDiagram(null);
    setSavedNotes(null);
    void api
      .getSession(id)
      .then((loaded) => {
        if (!mountedRef.current) return;
        if (!loaded || loaded.mode !== "system_design") {
          setLoadError("Session not found.");
          return;
        }
        setDetail(loaded);
        if (loaded.isMock) {
          void defaultWorkspaceStore.load(id).then((workspace) => {
            if (!mountedRef.current || !workspace) return;
            setSavedDiagram(workspace.diagram);
            if (workspace.notes) setSavedNotes(workspace.notes);
          });
        }
      })
      .catch((err) => {
        if (!mountedRef.current) return;
        setLoadError(err instanceof Error ? err.message : "Could not load session.");
      });
  }, [api, id]);

  useEffect(() => {
    mountedRef.current = true;
    loadSession();
    return () => {
      mountedRef.current = false;
    };
  }, [loadSession]);

  const rawTabParam = searchParams.get("tab") as DetailTab | null;
  const rawTurnParam = searchParams.get("turn");
  const rawAtMsParam = searchParams.get("at_ms");
  const soughtKeyRef = useRef<string | null>(null);

  useEffect(() => {
    if (!rawTurnParam) return;
    const parsed = Number.parseInt(rawTurnParam, 10);
    if (Number.isFinite(parsed) && parsed > 0) {
      setHighlightedTurn(parsed);
    }
  }, [rawTurnParam]);

  useEffect(() => {
    if (!detail || detail.isMock || !rawAtMsParam) return;
    if (!hasPlayableAudio(detail.audio)) return;
    const atMs = Number.parseInt(rawAtMsParam, 10);
    if (!Number.isFinite(atMs) || atMs < 0) return;
    const seekKey = `${detail.session.id}:${rawTurnParam ?? ""}:${atMs}`;
    if (soughtKeyRef.current === seekKey) return;
    soughtKeyRef.current = seekKey;
    transcriptAudio.playerRef.current?.playFrom(atMs / 1000);
  }, [detail, rawAtMsParam, rawTurnParam, transcriptAudio.playerRef]);

  useEffect(() => {
    if (highlightedTurn === null) return;
    if (rawTabParam ? rawTabParam !== "transcript" : !detail?.isMock && !rawTurnParam) return;
    const node = turnRowRefs.current.get(highlightedTurn);
    node?.scrollIntoView?.({ behavior: "smooth", block: "center" });
  }, [highlightedTurn, rawTabParam, detail]);

  useEffect(() => {
    const currentTab = rawTabParam ?? "default";
    if (prevTabRef.current === null) {
      prevTabRef.current = currentTab;
      return;
    }
    if (prevTabRef.current === currentTab) return;
    prevTabRef.current = currentTab;
    const activeBtn = tablistRef.current?.querySelector<HTMLButtonElement>(
      '[role="tab"][aria-selected="true"]',
    );
    activeBtn?.scrollIntoView?.({ inline: "nearest", block: "nearest", behavior: "smooth" });
  }, [rawTabParam]);

  if (loadError) {
    return (
      <main className="wrap stack" style={{ gap: 12 }}>
        <Link
          to="/review/system-design"
          className="dim back-link"
          style={{ fontSize: "0.875rem", textDecoration: "none" }}
        >
          ← All system design sessions
        </Link>
        <div className="card row" role="alert">
          <p className="dim grow">{loadError}</p>
          <button className="btn" type="button" onClick={loadSession}>
            Retry
          </button>
        </div>
      </main>
    );
  }

  if (!detail) {
    return (
      <main className="wrap">
        <p className="dim">Loading session…</p>
      </main>
    );
  }

  const isMock = Boolean(detail.isMock);
  const tabs = isMock ? MOCK_TABS : REAL_TABS;
  const rawTab = searchParams.get("tab") as DetailTab | null;
  const activeTab: DetailTab =
    rawTab && tabs.some((item) => item.id === rawTab)
      ? rawTab
      : isMock || rawTurnParam
        ? "transcript"
        : "overview";
  const totalSeconds = detail.session.durationSeconds;
  const trimmed = query.trim().toLowerCase();
  const indexedTurns = detail.turns.map((turn, idx) => ({ turn, turnNumber: idx + 1 }));
  const shownTurns = indexedTurns.filter(
    ({ turn }) => !trimmed || turn.text.toLowerCase().includes(trimmed),
  );
  const markers: SeekMarker[] = detail.turns
    .filter((turn) => turn.cut !== undefined)
    .map((turn) => ({ atSeconds: turn.at + (turn.cut ?? 0), kind: "cut" }));

  let activeTurnAt = -1;
  for (const { turn } of shownTurns) {
    if (turn.at <= pos) activeTurnAt = turn.at;
  }

  const diagramSnapshot = isMock ? (savedDiagram ?? detail.diagramSnapshot) : detail.diagramSnapshot;
  const displayNotes = isMock ? (savedNotes ?? detail.notes) : detail.notes;

  return (
    <main className="wrap">
      <header className="stack" style={{ gap: 10 }}>
        <Link
          to="/review/system-design"
          className="dim back-link"
          style={{ fontSize: "0.875rem", textDecoration: "none" }}
        >
          ← All system design sessions
        </Link>
        <div className="row">
          <div className="grow review-header-title">
            <div className="row" style={{ gap: 8 }}>
              <div className="eyebrow">System design interview</div>
              {detail.session.persona && (
                <span className="tag persona-badge" data-testid="review-persona">
                  <PersonaAvatar persona={detail.session.persona} size={24} decorative />
                  <span>Interviewer: {personaLabel(detail.session.persona)}</span>
                </span>
              )}
            </div>
            <h1>{detail.session.title}</h1>
          </div>
          <div className="row header-actions">
            <span className={`pill ${detail.statusPill[0]}`}>{detail.statusPill[1]}</span>
            {detail.session.resumable && (
              <ResumeSessionLink session={detail.session}>Resume this session</ResumeSessionLink>
            )}
            {!isMock && api.exportSessionUrl && (
              <a
                className="btn"
                href={api.exportSessionUrl(detail.session.id)}
                download="transcript.json"
              >
                Export
              </a>
            )}
            <button
              className="btn danger"
              type="button"
              disabled={inProgress || sessionDelete.deleting}
              title={inProgress ? IN_PROGRESS_DELETE_REASON : undefined}
              onClick={sessionDelete.openConfirm}
            >
              Delete session
            </button>
          </div>
        </div>
        {sessionDelete.confirming && (
          <DeleteSessionConfirm
            className="header-confirm"
            deleting={sessionDelete.deleting}
            error={sessionDelete.error}
            onConfirm={() => void sessionDelete.confirmDelete()}
            onCancel={sessionDelete.cancelConfirm}
          />
        )}
        {detail.session.resumable && (
          <p className="dim" data-testid="paused-note">
            This session was paused. Resume it to pick up where you stopped, or delete it.
          </p>
        )}
        <div className="dim row" style={{ gap: 18, fontSize: "0.875rem" }}>
          <span>{detail.dateLabel}</span>
          <span className="mono">Active time {detail.session.dur}</span>
          <span>
            {detail.turnCount} {detail.turnCount === 1 ? "turn" : "turns"}
          </span>
        </div>
      </header>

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
          onOpenTargetTab={() => setSearchParams({ tab: "scorecard" })}
        />
      )}

      <div className="tabs-scroll" style={{ marginTop: 18 }}>
        <nav
          ref={tablistRef}
          className="tabs"
          role="tablist"
          aria-label="Review sections"
          onKeyDown={(event) => {
            const idx = tabs.findIndex((item) => item.id === activeTab);
            if (idx < 0) return;
            let nextIdx = -1;
            if (event.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
            else if (event.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
            else if (event.key === "Home") nextIdx = 0;
            else if (event.key === "End") nextIdx = tabs.length - 1;
            if (nextIdx < 0) return;
            event.preventDefault();
            setSearchParams({ tab: tabs[nextIdx].id });
            const buttons = event.currentTarget.querySelectorAll<HTMLButtonElement>('[role="tab"]');
            buttons[nextIdx]?.focus();
          }}
        >
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={activeTab === tab.id}
              onClick={() => setSearchParams({ tab: tab.id })}
            >
              {tab.label}
            </button>
          ))}
        </nav>
      </div>

      {activeTab === "overview" && !isMock && (
        <>
          {hasPlayableAudio(detail.audio) && (
            <SessionAudioPlayer
              ref={transcriptAudio.playerRef}
              audio={detail.audio}
              markers={turnMarkers(detail.turns)}
              onPosition={transcriptAudio.onPosition}
            />
          )}
          <ReviewOverview
            detail={detail}
            canSeek={(n) => {
              const turn = detail.turns[n - 1];
              return Boolean(turn) && transcriptAudio.isSeekable(turn);
            }}
            onSeekTurn={(n) => transcriptAudio.playTurn(detail.turns[n - 1])}
            onRetry={scorecardPolling.handleRetry}
            retrying={scorecardPolling.retrying}
            retryError={scorecardPolling.retryError}
            onSelectTurn={(turnNumber) => {
              setQuery("");
              setHighlightedTurn(turnNumber);
              setSearchParams({ tab: "transcript" });
            }}
          />
        </>
      )}

      {activeTab === "transcript" && (
        <>
          {isMock ? (
            <AudioPlayer
              totalSeconds={totalSeconds}
              positionSeconds={pos}
              playing={playing}
              markers={markers}
              legend={[{ color: "var(--bad)", label: "Where you interrupted the agent" }]}
              onSeek={(sec) => setPos(sec)}
              onTogglePlay={() => setPlaying((prev) => !prev)}
            />
          ) : (
            <SessionAudioPlayer
              ref={transcriptAudio.playerRef}
              audio={detail.audio}
              markers={turnMarkers(detail.turns)}
              onPosition={transcriptAudio.onPosition}
            />
          )}

          <section className="card">
            <div className="row" style={{ marginBottom: 8 }}>
              <input
                type="search"
                className="grow"
                placeholder="Search this session"
                aria-label="Search this session"
                value={query}
                onChange={(event) => setQuery(event.target.value)}
              />
              {trimmed && (
                <span className="dim" style={{ fontSize: "0.8125rem" }}>
                  {shownTurns.length} of {detail.turns.length} turns
                </span>
              )}
            </div>
            <div>
              {detail.turns.length === 0 ? (
                <p className="dim" style={{ padding: "14px 0" }}>
                  No spoken turns were recorded in this session.
                </p>
              ) : shownTurns.length === 0 ? (
                <p className="dim" style={{ padding: "14px 0" }}>
                  Nothing in this session matches that.
                </p>
              ) : (
                shownTurns.map(({ turn, turnNumber }, index) => {
                  const sessionPersona = detail.session.persona;
                  const isAgentTurn =
                    turn.kind === "agent" || (turn.kind?.split(" ").includes("agent") ?? false);
                  const showAvatar = Boolean(sessionPersona && isAgentTurn);
                  const seekable = transcriptAudio.isSeekable(turn);
                  const playingNow = !isMock && transcriptAudio.activeTurn === turn;
                  const isHighlighted = highlightedTurn === turnNumber;
                  const audioRef = transcriptAudio.registerRow(turn);
                  return (
                    <div
                      key={`${turn.at}-${index}`}
                      data-turn-number={turnNumber}
                      ref={(node) => {
                        audioRef(node);
                        if (node) {
                          turnRowRefs.current.set(turnNumber, node);
                        } else {
                          turnRowRefs.current.delete(turnNumber);
                        }
                      }}
                      className={`turn${isMock ? " clickable" : ""} ${turn.kind ?? ""}${
                        showAvatar ? " has-avatar" : ""
                      }${isMock && turn.at === activeTurnAt ? " now" : ""}${
                        playingNow || isHighlighted ? " now" : ""
                      }`}
                      tabIndex={isMock ? 0 : undefined}
                      onClick={isMock ? () => setPos(turn.at) : undefined}
                      onKeyDown={
                        isMock
                          ? (event) => {
                              if (event.key === "Enter" || event.key === " ") setPos(turn.at);
                            }
                          : undefined
                      }
                    >
                      <div className="who">
                        {seekable ? (
                          <TurnSeekButton
                            label={`Play ${turn.who} turn from ${formatClock(turn.audioStart ?? 0)}`}
                            onPlay={() => transcriptAudio.playTurn(turn)}
                          >
                            {turn.who}
                          </TurnSeekButton>
                        ) : (
                          turn.who
                        )}
                        <span className="faint mono turn-num">Turn {turnNumber}</span>
                      </div>
                      {showAvatar && sessionPersona && (
                        <div className="turn-avatar">
                          <PersonaAvatar persona={sessionPersona} size={32} />
                        </div>
                      )}
                      <div className="body">
                        <HighlightText text={turn.text} query={query} />
                      </div>
                      <div className="time">
                        {seekable ? (
                          <TurnSeekButton
                            label={`Play from ${formatClock(turn.audioStart ?? 0)}`}
                            onPlay={() => transcriptAudio.playTurn(turn)}
                          >
                            {formatClock(turn.audioStart ?? turn.at)}
                          </TurnSeekButton>
                        ) : (
                          formatClock(turn.at)
                        )}
                      </div>
                      {turn.note && (
                        <div className="meta">
                          <span className="pill warn plain">{turn.note}</span>
                        </div>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </section>
        </>
      )}

      {activeTab === "chat" && !isMock && <ReviewChatPanel sessionId={detail.session.id} />}

      {activeTab === "scorecard" &&
        (isMock ? (
          <section className="stack" style={{ marginTop: 16 }}>
            <div className="card stack">
              <div className="row">
                <h2>Overall</h2>
                <span className="tag">Example data</span>
              </div>
              <div className="row" style={{ gap: 12 }}>
                <span className={`pill ${detail.overallTone}`}>{detail.overallLabel}</span>
                <span className="dim">{detail.overallSummary}</span>
              </div>
              <p className="faint" style={{ fontSize: "0.8125rem" }}>
                Written after the session ended by the same local model, with more thinking time
                than during the conversation. It is a practice signal, not a real interview result.
              </p>
            </div>

            <div className="card stack">
              <h2>Six points</h2>
              <div className="axes">
                {detail.axes.map((axis) => (
                  <div className="axis" key={axis.name}>
                    <span className="name">{axis.name}</span>
                    <span
                      className="score-dots"
                      role="img"
                      aria-label={`${axis.score} out of 5`}
                    >
                      {[1, 2, 3, 4, 5].map((n) => (
                        <i
                          key={n}
                          className={`${n <= axis.score ? "on" : ""}${
                            axis.score <= 2 ? " low" : ""
                          }`}
                        />
                      ))}
                    </span>
                    <span className="why">{axis.why}</span>
                  </div>
                ))}
              </div>
            </div>

            <div className="card stack">
              <h2>Three drills for next time</h2>
              <ol style={{ margin: 0, paddingLeft: 20 }}>
                {detail.drills.map((drill) => (
                  <li key={drill}>{drill}</li>
                ))}
              </ol>
            </div>
          </section>
        ) : (
          <ScorecardPanel
            scorecard={detail.scorecard}
            onRetry={scorecardPolling.handleRetry}
            onSelectTurn={(turnNumber) => {
              setQuery("");
              setHighlightedTurn(turnNumber);
              setSearchParams({ tab: "transcript" });
            }}
            retrying={scorecardPolling.retrying}
            retryError={scorecardPolling.retryError}
          />
        ))}

      {activeTab === "work" && (
        <ReviewWorkSection
          notes={displayNotes}
          diagramSnapshot={diagramSnapshot}
          diagramPngUrl={detail.hasDiagramPng ? detail.diagramPngUrl : null}
          isMock={isMock}
        />
      )}

      {activeTab === "image" &&
        (isMock ? (
          <div style={{ marginTop: 16 }}>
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

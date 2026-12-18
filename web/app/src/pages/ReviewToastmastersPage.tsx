import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useParams, useSearchParams } from "react-router-dom";
import {
  isSessionInProgress,
  personaLabel,
  useApi,
  type SessionAudio,
  type ToastmastersDetail,
  type ToastmastersTurn,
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
import { DeliveryReportPanel } from "../components/DeliveryReportPanel";
import { HighlightText } from "../components/HighlightText";
import { ImageReviewSection } from "../components/ImageReviewSection";
import { ImageReviewTab } from "../components/ImageReviewTab";
import { PersonaAvatar } from "../components/PersonaAvatar";
import { SessionAudioPlayer, TurnSeekButton, hasPlayableAudio } from "../components/SessionAudioPlayer";
import { ReviewChatPanel } from "../components/ReviewChatPanel";
import { ReviewWorkSection } from "../components/ReviewWorkSection";
import { ScoringStatusBanner } from "../components/ScoringStatusBanner";
import {
  WrittenEvaluationPanel,
  useWrittenEvalPolling,
} from "../components/WrittenEvaluationPanel";
import { turnMarkers, useAudioStatusPolling, useTranscriptAudio } from "../hooks/useTranscriptAudio";
import { formatClock } from "../utils/format";

type DetailTab = "transcript" | "chat" | "report" | "summary" | "work" | "image";

const MOCK_TABS: Array<{ id: DetailTab; label: string }> = [
  { id: "transcript", label: "Transcript" },
  { id: "report", label: "Delivery report" },
  { id: "summary", label: "Written evaluation" },
  { id: "image", label: "Image review" },
];

const REAL_TABS: Array<{ id: DetailTab; label: string }> = [
  { id: "transcript", label: "Transcript" },
  { id: "chat", label: "Chat" },
  { id: "report", label: "Delivery report" },
  { id: "summary", label: "Written evaluation" },
  { id: "work", label: "Notes and diagram" },
  { id: "image", label: "Image review" },
];

function plainTurnText(turn: ToastmastersTurn): string {
  return turn.segs
    .map((seg) => (seg[0] === "g" ? "" : seg[1]))
    .join(" ")
    .toLowerCase();
}

function PaceChart({ values }: { values: number[] }) {
  const width = 640;
  const height = 230;
  const left = 44;
  const right = 16;
  const top = 18;
  const bottom = 34;
  const min = 100;
  const max = 200;

  const x = (index: number) =>
    left + (index / Math.max(1, values.length - 1)) * (width - left - right);
  const y = (val: number) => top + (1 - (val - min) / (max - min)) * (height - top - bottom);
  const pts = values.map((val, index) => `${x(index)},${y(val)}`);
  const areaPoints = `${left},${y(min)} ${pts.join(" ")} ${x(values.length - 1)},${y(min)}`;

  return (
    <svg
      className="chart"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`Words per minute in 30 second blocks, from ${values[0]} to ${values[values.length - 1]}`}
    >
      {[100, 125, 150, 175, 200].map((val) => (
        <g key={val}>
          <line className="grid" x1={left} x2={width - right} y1={y(val)} y2={y(val)} />
          <text x={left - 8} y={y(val) + 4} textAnchor="end">
            {val}
          </text>
        </g>
      ))}
      {[0, 4, 8, values.length - 1].map((idx) => {
        const anchor = idx === 0 ? "start" : idx === values.length - 1 ? "end" : "middle";
        return (
          <text key={idx} x={x(idx)} y={height - 12} textAnchor={anchor}>
            {formatClock(idx * 30).replace(/^0/, "")}
          </text>
        );
      })}
      <polygon className="area" points={areaPoints} opacity={0.7} />
      <polyline className="line" points={pts.join(" ")} />
      {values.map((val, idx) => (
        <circle
          key={idx}
          className="pt"
          cx={x(idx)}
          cy={y(val)}
          r={idx === 0 || idx === values.length - 1 ? 5 : 3}
        />
      ))}
      <text className="lab" x={x(0)} y={y(values[0]) - 10} textAnchor="start">
        {values[0]}
      </text>
      <text
        className="lab"
        x={x(values.length - 1)}
        y={y(values[values.length - 1]) - 10}
        textAnchor="end"
      >
        {values[values.length - 1]}
      </text>
    </svg>
  );
}

export function ReviewToastmastersPage() {
  const api = useApi();
  const { id = "" } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();

  const [detail, setDetail] = useState<ToastmastersDetail | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [highlightedTurn, setHighlightedTurn] = useState<number | null>(null);
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(false);

  const mountedRef = useRef(true);
  const turnRowRefs = useRef<Map<number, HTMLDivElement>>(new Map());
  const tablistRef = useRef<HTMLElement | null>(null);
  const prevTabRef = useRef<string | null>(null);
  const soughtKeyRef = useRef<string | null>(null);
  const inProgress = detail ? isSessionInProgress(detail.session.status) : false;
  const sessionDelete = useDetailSessionDelete(
    detail?.session.id,
    inProgress,
    "/review/toastmasters",
  );
  const diagramPolling = useDiagramAnalysisPolling(api, id, detail, "toastmasters", setDetail);
  const writtenEvalPolling = useWrittenEvalPolling(api, id, detail, setDetail);
  const transcriptAudio = useTranscriptAudio(
    detail?.turns ?? [],
    !detail?.isMock && hasPlayableAudio(detail?.audio),
  );
  const applyAudio = useCallback(
    (next: SessionAudio) => setDetail((prev) => (prev ? { ...prev, audio: next } : prev)),
    [],
  );
  useAudioStatusPolling(api, id, detail?.audio, applyAudio);

  const loadSession = useCallback(() => {
    setDetail(null);
    setLoadError(null);
    void api
      .getSession(id)
      .then((loaded) => {
        if (!mountedRef.current) return;
        if (!loaded || loaded.mode !== "toastmasters") {
          setLoadError("Session not found.");
          return;
        }
        setDetail(loaded);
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
    if (rawTabParam && rawTabParam !== "transcript") return;
    const node = turnRowRefs.current.get(highlightedTurn);
    node?.scrollIntoView?.({ behavior: "smooth", block: "center" });
  }, [highlightedTurn, rawTabParam, detail]);

  useEffect(() => {
    const currentTab = rawTabParam ?? "transcript";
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
          to="/review/toastmasters"
          className="dim back-link"
          style={{ fontSize: "0.875rem", textDecoration: "none" }}
        >
          ← All Toastmasters sessions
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
  const hasWork = Boolean(
    detail.notes?.trim() || detail.diagramSnapshot || detail.hasDiagramPng,
  );
  const tabs = isMock
    ? MOCK_TABS
    : REAL_TABS.filter((tab) => tab.id !== "work" || hasWork);
  const rawTab = searchParams.get("tab") as DetailTab | null;
  const activeTab: DetailTab =
    rawTab && tabs.some((item) => item.id === rawTab) ? rawTab : "transcript";

  const totalSeconds = detail.session.durationSeconds;
  const trimmed = query.trim().toLowerCase();
  const shownTurns = detail.turns.filter(
    (turn) => !trimmed || plainTurnText(turn).includes(trimmed),
  );
  const markers: SeekMarker[] = [
    ...detail.pauses
      .filter((pause) => pause.kind === "long")
      .map((pause) => ({ atSeconds: pause.atSeconds, kind: "pause" as const })),
    ...detail.turns
      .filter((turn) => turn.cut !== undefined)
      .map((turn) => ({ atSeconds: turn.at + (turn.cut ?? 0), kind: "cut" as const })),
  ];

  let activeTurnAt = -1;
  for (const turn of shownTurns) {
    if (turn.at <= pos) activeTurnAt = turn.at;
  }

  const maxFillerCount = Math.max(1, ...detail.fillers.map((item) => item.count));

  return (
    <main className="wrap">
      <header className="stack" style={{ gap: 10 }}>
        <Link
          to="/review/toastmasters"
          className="dim back-link"
          style={{ fontSize: "0.875rem", textDecoration: "none" }}
        >
          ← All Toastmasters sessions
        </Link>
        <div className="row">
          <div className="grow review-header-title">
            <div className="row" style={{ gap: 8 }}>
              <div className="eyebrow">Toastmasters speech</div>
              {detail.session.persona && (
                <span className="tag persona-badge" data-testid="review-persona">
                  <PersonaAvatar persona={detail.session.persona} size={24} decorative />
                  <span>Evaluator: {personaLabel(detail.session.persona)}</span>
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
          <span>{detail.presetLabel}</span>
        </div>
      </header>

      {!isMock && (
        <ScoringStatusBanner
          status={detail.writtenEvaluation?.status}
          analysisStatus={detail.diagramAnalysis?.status}
          error={detail.writtenEvaluation?.error}
          retryError={writtenEvalPolling.retryError}
          retrying={writtenEvalPolling.retrying}
          onRetry={writtenEvalPolling.handleRetry}
          targetTabLabel="Written evaluation"
          isTargetTabActive={activeTab === "summary"}
          onOpenTargetTab={() => setSearchParams({ tab: "summary" })}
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

      {isMock && (activeTab === "transcript" || activeTab === "report") && (
        <AudioPlayer
          totalSeconds={totalSeconds}
          positionSeconds={pos}
          playing={playing}
          markers={markers}
          legend={[
            { color: "var(--warn)", label: "Long pause" },
            { color: "var(--bad)", label: "Where you interrupted the agent" },
          ]}
          onSeek={(sec) => setPos(sec)}
          onTogglePlay={() => setPlaying((prev) => !prev)}
        />
      )}

      {!isMock && activeTab === "transcript" && (
        <SessionAudioPlayer
          ref={transcriptAudio.playerRef}
          audio={detail.audio}
          markers={turnMarkers(detail.turns)}
          onPosition={transcriptAudio.onPosition}
        />
      )}

      {activeTab === "transcript" && (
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
              shownTurns.map((turn, index) => {
                const sessionPersona = detail.session.persona;
                const turnNumber = detail.turns.indexOf(turn) + 1;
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
                    </div>
                    {showAvatar && sessionPersona && (
                      <div className="turn-avatar">
                        <PersonaAvatar persona={sessionPersona} size={32} />
                      </div>
                    )}
                    <div className="body">
                      {turn.segs.map((seg, segIndex) => {
                        const spacer = segIndex > 0 ? " " : "";
                        if (seg[0] === "t") {
                          return (
                            <span key={segIndex}>
                              {spacer}
                              <HighlightText text={seg[1]} query={query} />
                            </span>
                          );
                        }
                        if (seg[0] === "f") {
                          return (
                            <span key={segIndex}>
                              {spacer}
                              <span className="filler">
                                <HighlightText text={seg[1]} query={query} />
                              </span>
                            </span>
                          );
                        }
                        if (seg[0] === "r") {
                          return (
                            <span key={segIndex}>
                              {spacer}
                              <span className="rest">
                                <HighlightText text={seg[1]} query={query} />
                              </span>
                            </span>
                          );
                        }
                        return (
                          <span key={segIndex}>
                            {spacer}
                            <span className={seg[1] >= 1500 ? "gap long" : "gap"}>
                              [{(seg[1] / 1000).toFixed(1)} s]
                            </span>
                          </span>
                        );
                      })}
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
      )}

      {activeTab === "chat" && !isMock && (
        <ReviewChatPanel sessionId={detail.session.id} mode="toastmasters" />
      )}

      {activeTab === "report" &&
        (isMock ? (
          <section className="stack">
            {detail.timingSource === "vad_degraded" && (
              <div className="banner warn" role="status">
                <div className="grow">
                  <b>Approximate.</b> Word timings were not usable for this speech, so pace, filler
                  and pause numbers are estimated from the word count and the silences. Treat them
                  as rough.
                </div>
              </div>
            )}

            <div className="card stack">
              <div className="row">
                <h2>Delivery</h2>
                <span className="tag">Example data</span>
                <span className="faint" style={{ fontSize: "0.8125rem", marginLeft: "auto" }}>
                  Word timings from the live recognizer
                </span>
              </div>
              <div className="tiles">
                <div className="tile">
                  <span className="v">{detail.speechDurationLabel}</span>
                  <span className="l">Speech length, in range</span>
                </div>
                <div className="tile">
                  <span className="v">{detail.overallWpm}</span>
                  <span className="l">Words per minute</span>
                </div>
                <div className="tile">
                  <span className="v">{detail.articulationWpm}</span>
                  <span className="l">Words per minute, excluding pauses</span>
                </div>
                <div className="tile">
                  <span className="v">{detail.fillerTotal}</span>
                  <span className="l">Filler words, {detail.fillerRatePerMin} a minute</span>
                </div>
                <div className="tile">
                  <span className="v">{detail.longPauseCount}</span>
                  <span className="l">Long pauses, 1.5 s or more</span>
                </div>
              </div>
            </div>

            <div className="card stack">
              <h2>Timing</h2>
              <div className="range" aria-hidden="true">
                <div
                  className="win"
                  style={{
                    left: `${detail.timingWindowPercent.left}%`,
                    width: `${detail.timingWindowPercent.width}%`,
                  }}
                />
                <div
                  className="me"
                  style={{ left: `${detail.timingWindowPercent.marker}%` }}
                >
                  <b>{detail.speechDurationLabel}</b>
                </div>
              </div>
              <div className="range-labels" aria-hidden="true">
                {detail.timingScaleLabels.map((item) => (
                  <span key={item.text} style={{ left: `${item.left}%` }}>
                    {item.text}
                  </span>
                ))}
              </div>
              <p className="dim" style={{ fontSize: "0.875rem" }}>
                {detail.timingSummary}
              </p>
            </div>

            <div className="card stack">
              <h2>Pace over time</h2>
              <PaceChart values={detail.wpmBuckets} />
              <p className="dim" style={{ fontSize: "0.875rem" }}>
                {detail.paceSummary}
              </p>
            </div>

            <div className="card stack">
              <h2>Filler words</h2>
              <div className="bars">
                {detail.fillers.map((filler) => (
                  <div className="bar" key={filler.word}>
                    <span>{filler.word}</span>
                    <span className="b">
                      <i style={{ width: `${(filler.count / maxFillerCount) * 100}%` }} />
                    </span>
                    <span className="mono">{filler.count}</span>
                  </div>
                ))}
              </div>
              <p className="faint" style={{ fontSize: "0.8125rem" }}>
                Counts come from the final transcript. They have not been checked against a
                hand-labelled recording.
              </p>
            </div>

            <div className="card stack">
              <h2>Pauses</h2>
              <div className="scroll-x">
                <table>
                  <thead>
                    <tr>
                      <th>At</th>
                      <th>Length</th>
                      <th>Kind</th>
                      <th />
                    </tr>
                  </thead>
                  <tbody>
                    {detail.pauses.map((pause) => (
                      <tr key={pause.atSeconds}>
                        <td className="mono">{formatClock(pause.atSeconds)}</td>
                        <td className="mono">{pause.lengthSeconds.toFixed(1)} s</td>
                        <td>
                          <span className={pause.kind === "long" ? "pill warn" : "pill plain"}>
                            {pause.kind === "long" ? "Long pause" : "Hesitation"}
                          </span>
                        </td>
                        <td>
                          <button
                            className="btn"
                            type="button"
                            onClick={() => {
                              setPos(Math.max(0, pause.atSeconds - 2));
                              setPlaying(true);
                            }}
                          >
                            Play from here
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        ) : (
          <DeliveryReportPanel metrics={detail.metrics} />
        ))}

      {activeTab === "summary" &&
        (isMock ? (
          <section className="card sum" style={{ marginTop: 16 }}>
            <div className="row">
              <h2>Written evaluation</h2>
              <span className="tag">Deep write-up</span>
            </div>
            <p className="dim" style={{ marginTop: 6 }}>
              Written after the session ended, with more thinking time than the spoken version.
            </p>
            <h3>Commend</h3>
            <p>{detail.writtenEval.commend1}</p>
            <h3>Recommend</h3>
            <ul>
              {detail.writtenEval.recommendations.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
            <h3>Commend</h3>
            <p>{detail.writtenEval.commend2}</p>
          </section>
        ) : (
          <WrittenEvaluationPanel
            evaluation={detail.writtenEvaluation}
            onRetry={writtenEvalPolling.handleRetry}
            retrying={writtenEvalPolling.retrying}
            retryError={writtenEvalPolling.retryError}
          />
        ))}

      {activeTab === "work" && !isMock && (
        <ReviewWorkSection
          notes={detail.notes ?? ""}
          diagramSnapshot={detail.diagramSnapshot ?? null}
          diagramPngUrl={detail.hasDiagramPng ? detail.diagramPngUrl : null}
        />
      )}

      {activeTab === "image" &&
        (isMock ? (
          <div style={{ marginTop: 16 }}>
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

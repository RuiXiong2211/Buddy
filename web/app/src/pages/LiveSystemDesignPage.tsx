import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { useApi } from "../api";
import {
  DEFAULT_PERSONA_ID,
  isPersonaId,
  personaLabel,
  type PersonaId,
} from "../api/personas";
import {
  listMicDevices,
  startMicCapture,
  type MicCaptureHandle,
  type MicDeviceInfo,
} from "../audio/capture";
import {
  InlineLoadModelsButton,
  useModelsLoadedRetry,
} from "../components/InlineLoadModelsButton";
import { InterviewClock } from "../components/InterviewClock";
import { MicMeter, createMicLevelBus } from "../components/MicMeter";
import { PersonaAvatar } from "../components/PersonaAvatar";
import { SplitView } from "../components/resize";
import { WorkspacePanel, type WorkspacePanelHandle } from "../components/WorkspacePanel";
import { useResumeRestore } from "../hooks/useResumeRestore";
import { useSmoothReveal } from "../hooks/useSmoothReveal";
import {
  WS_CLOSE_WARMING_UP,
  formatSessionError,
  type SessionStateName,
} from "../protocol/messages";
import { SessionClient, type SessionSnapshot } from "../protocol/session-client";
import { restoredTranscript } from "../utils/restore";
import { copyText, defaultWsUrl, formatClock } from "../utils/format";

interface LiveRouteState {
  topic?: string;
  persona?: PersonaId;
  headphones?: boolean;
  sessionId?: string;
  deviceId?: string;
  autoStart?: boolean;
}

const STATE_UI: Record<
  string,
  { pill: string; cls: string; main: string; sub: string; meter: boolean; wave: boolean }
> = {
  idle: {
    pill: "Ready",
    cls: "",
    main: "Ready",
    sub: "Connect microphone to begin.",
    meter: false,
    wave: false,
  },
  active_listening: {
    pill: "Listening",
    cls: "accent",
    main: "Listening",
    sub: "Speak when you're ready.",
    meter: true,
    wave: false,
  },
  active_thinking: {
    pill: "Thinking",
    cls: "",
    main: "Thinking",
    sub: "Working on a reply.",
    meter: false,
    wave: false,
  },
  active_speaking: {
    pill: "Speaking",
    cls: "accent",
    main: "Speaking",
    sub: "Start talking to interrupt.",
    meter: false,
    wave: true,
  },
  paused: {
    pill: "Paused",
    cls: "warn",
    main: "Paused",
    sub: "Nothing is being recorded.",
    meter: false,
    wave: false,
  },
  disconnected_grace: {
    pill: "Reconnecting",
    cls: "warn",
    main: "Reconnecting",
    sub: "Your speech is kept for up to 30 s.",
    meter: false,
    wave: false,
  },
  ended: {
    pill: "Ended",
    cls: "ok",
    main: "Ended",
    sub: "Session finished.",
    meter: false,
    wave: false,
  },
};

function isActiveState(state: SessionStateName): boolean {
  return (
    state === "active_listening" ||
    state === "active_thinking" ||
    state === "active_speaking"
  );
}

export function LiveSystemDesignPage() {
  const api = useApi();
  const location = useLocation();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const routeState = (location.state as LiveRouteState | null) ?? null;

  const topic = routeState?.topic || searchParams.get("topic") || "Design a link shortener";
  const rawPersona = routeState?.persona ?? searchParams.get("persona");
  const persona: PersonaId = isPersonaId(rawPersona) ? rawPersona : DEFAULT_PERSONA_ID;
  const wsUrl = searchParams.get("ws") || defaultWsUrl();
  const shouldAutoStart = Boolean(routeState?.autoStart || searchParams.get("ws"));

  const restore = useResumeRestore(routeState?.sessionId);
  const [headphones, setHeadphones] = useState<boolean>(Boolean(routeState?.headphones));
  const [mics, setMics] = useState<MicDeviceInfo[]>([
    { deviceId: "default", label: "MacBook Pro Microphone" },
  ]);
  const [selectedMic, setSelectedMic] = useState<string>(routeState?.deviceId || "default");
  const [micError, setMicError] = useState<string | null>(null);
  const [confirmEnd, setConfirmEnd] = useState(false);
  const [ending, setEnding] = useState(false);
  const [retryingOpening, setRetryingOpening] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [startedAt] = useState(() =>
    new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
  );
  const [sessionState, setSessionState] = useState<SessionSnapshot>({
    connection: "idle",
    sessionId: routeState?.sessionId ?? null,
    mode: "system_design",
    state: "idle",
    sessionMs: 0,
    turnId: 0,
    transcript: [],
    partial: null,
    timerSignals: [],
    warnings: [],
    lowPowerWarning: false,
    lastError: null,
    lastInfo: null,
    closeCode: null,
    graceRemainingS: 10,
    reconnectAttempt: 0,
    droppedAudioFrames: 0,
    speechEnded: false,
    speechEvalDelivered: false,
  });

  const clientRef = useRef<SessionClient | null>(null);
  const captureRef = useRef<MicCaptureHandle | null>(null);
  const workspaceRef = useRef<WorkspacePanelHandle | null>(null);
  const logRef = useRef<HTMLDivElement | null>(null);
  const confirmRef = useRef<HTMLDivElement | null>(null);
  const unmountTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const mountedRef = useRef(true);
  const captureGenRef = useRef(0);
  const pinnedToBottomRef = useRef(true);
  const micBusRef = useRef(createMicLevelBus());

  function showToast(text: string) {
    setToast(text);
    setTimeout(() => {
      setToast((current) => (current === text ? null : current));
    }, 3000);
  }

  useEffect(() => {
    let cancelled = false;
    void listMicDevices().then((devices) => {
      if (cancelled || devices.length === 0) return;
      setMics(devices);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const isAgentPartial = sessionState.partial?.speaker === "agent";
  const agentReveal = useSmoothReveal({
    text: isAgentPartial ? sessionState.partial!.text : null,
    clauseMs: isAgentPartial ? sessionState.partial!.clauseMs : undefined,
    active: isAgentPartial,
    turnKey: isAgentPartial ? sessionState.partial!.turnId : undefined,
  });

  useEffect(() => {
    const node = logRef.current;
    if (!node || !pinnedToBottomRef.current) return;
    const rafId = window.requestAnimationFrame(() => {
      if (pinnedToBottomRef.current) {
        node.scrollTop = node.scrollHeight;
      }
    });
    return () => window.cancelAnimationFrame(rafId);
  }, [sessionState.transcript, sessionState.partial, sessionState.state, agentReveal.fullText]);

  useEffect(() => {
    if (!confirmEnd) return;
    confirmRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
  }, [confirmEnd]);

  function handleLogScroll() {
    const node = logRef.current;
    if (!node) return;
    pinnedToBottomRef.current = node.scrollHeight - node.scrollTop - node.clientHeight < 48;
  }

  async function beginCapture(client: SessionClient, deviceId?: string) {
    const gen = ++captureGenRef.current;
    if (captureRef.current) {
      const prev = captureRef.current;
      captureRef.current = null;
      await prev.stop();
    }
    try {
      const handle = await startMicCapture({
        deviceId: deviceId && deviceId !== "default" ? deviceId : undefined,
        onFrame(pcm16k, tsMs) {
          client.sendAudioFrame(pcm16k, tsMs);
        },
        onLevel(level) {
          micBusRef.current.emit(level);
        },
        onDeviceChanged(label, sampleRate) {
          client.sendDeviceChanged(label, sampleRate);
          showToast(`Microphone switched to ${label}. Recording continues.`);
        },
        onEnded() {
          client.pause();
          if (mountedRef.current) {
            setMicError("Microphone disconnected. Session paused.");
          }
        },
      });
      if (!mountedRef.current || captureGenRef.current !== gen || clientRef.current !== client) {
        await handle.stop();
        return;
      }
      if (client.getState().state === "paused") {
        handle.setPaused(true);
      }
      captureRef.current = handle;
      setMicError(null);
    } catch {
      if (mountedRef.current && captureGenRef.current === gen) {
        setMicError("Microphone unavailable. Connected without live mic capture.");
      }
    }
  }

  function startSession() {
    if (clientRef.current) return;
    if (routeState?.sessionId && restore.status !== "ready") return;
    const client = new SessionClient({
      url: wsUrl,
      mode: "system_design",
      action: routeState?.sessionId ? "resume" : "new",
      sessionId: routeState?.sessionId,
      headphones,
      topic,
      persona,
      ...(restore.status === "ready"
        ? {
            initialTranscript: restoredTranscript(restore.info),
            initialSessionMs: restore.info.activeDurationMs,
          }
        : {}),
    });
    clientRef.current = client;
    client.subscribe((snap) => setSessionState(snap));
    client.connect();
    void beginCapture(client, selectedMic);
  }

  useEffect(() => {
    mountedRef.current = true;
    if (unmountTimerRef.current !== null) {
      clearTimeout(unmountTimerRef.current);
      unmountTimerRef.current = null;
    }
    if (shouldAutoStart && !routeState?.sessionId && !clientRef.current) {
      startSession();
    }
    return () => {
      unmountTimerRef.current = setTimeout(() => {
        unmountTimerRef.current = null;
        mountedRef.current = false;
        captureGenRef.current += 1;
        const capture = captureRef.current;
        captureRef.current = null;
        if (capture) void capture.stop();
        const client = clientRef.current;
        clientRef.current = null;
        if (client) void client.endAndClose();
      }, 0);
    };
  }, []);

  useEffect(() => {
    if (restore.status !== "ready") return;
    setSessionState((prev) =>
      prev.connection === "idle"
        ? {
            ...prev,
            transcript: restoredTranscript(restore.info),
            sessionMs: restore.info.activeDurationMs,
          }
        : prev,
    );
    if (shouldAutoStart && !clientRef.current) {
      startSession();
    }
  }, [restore.status]);

  function handlePause() {
    captureRef.current?.setPaused(true);
    clientRef.current?.pause();
    if (!clientRef.current) {
      setSessionState((prev) => ({ ...prev, state: "paused" }));
    }
  }

  function handleResume() {
    if (!clientRef.current) {
      startSession();
      return;
    }
    captureRef.current?.setPaused(false);
    clientRef.current.resume();
  }

  async function handleConfirmEnd() {
    if (ending) return;
    setEnding(true);
    setConfirmEnd(false);
    try {
      captureGenRef.current += 1;
      if (captureRef.current) {
        const capture = captureRef.current;
        captureRef.current = null;
        await capture.stop();
      }
      const liveSessionId = clientRef.current?.getState().sessionId ?? sessionState.sessionId;
      if (liveSessionId && workspaceRef.current) {
        const diagramPng = await workspaceRef.current.exportDiagramPng();
        await workspaceRef.current.flushSave(diagramPng);
      }
      if (clientRef.current) {
        await clientRef.current.endAndWait();
        await clientRef.current.close();
        clientRef.current = null;
      }
      navigate(liveSessionId ? `/review/system-design/${liveSessionId}` : "/review/system-design");
    } catch (err) {
      if (mountedRef.current) {
        showToast(err instanceof Error ? err.message : "Could not end session. Try again.");
      }
    } finally {
      if (mountedRef.current) {
        setEnding(false);
      }
    }
  }

  async function handleRetryOpening() {
    if (retryingOpening || ending) return;
    setRetryingOpening(true);
    try {
      captureGenRef.current += 1;
      if (captureRef.current) {
        const capture = captureRef.current;
        captureRef.current = null;
        await capture.stop();
      }
      const failedSessionId = clientRef.current?.getState().sessionId ?? sessionState.sessionId;
      if (clientRef.current) {
        await clientRef.current.endAndWait();
        await clientRef.current.close();
        clientRef.current = null;
      }
      if (failedSessionId) {
        await api.deleteSession(failedSessionId).catch(() => undefined);
      }
      if (!mountedRef.current) return;
      startSession();
    } finally {
      if (mountedRef.current) {
        setRetryingOpening(false);
      }
    }
  }

  function handleHeadphonesChange(checked: boolean) {
    setHeadphones(checked);
    clientRef.current?.setHeadphones(checked);
  }

  function handleMicChange(nextDeviceId: string) {
    setSelectedMic(nextDeviceId);
    if (clientRef.current) {
      void beginCapture(clientRef.current, nextDeviceId);
    }
  }

  const isModelsUnloadedError =
    sessionState.lastError?.code === "models_unloaded" && sessionState.connection === "closed";

  useModelsLoadedRetry(isModelsUnloadedError, () => {
    const prev = clientRef.current;
    clientRef.current = null;
    if (prev) void prev.close();
    startSession();
  });

  const displayKey =
    sessionState.connection === "reconnecting" && sessionState.closeCode !== WS_CLOSE_WARMING_UP
      ? "disconnected_grace"
      : sessionState.state;
  const ui = STATE_UI[displayKey] ?? STATE_UI.idle;
  const isPaused = sessionState.state === "paused";
  const isSpeaking = sessionState.state === "active_speaking";
  const isIdle =
    (sessionState.connection === "idle" || sessionState.connection === "closed") &&
    sessionState.state !== "ended" &&
    sessionState.state !== "paused";
  const clockActive =
    sessionState.connection !== "reconnecting" && isActiveState(sessionState.state);
  const headphonesLocked = sessionState.connection === "connected";

  const waveBars = Array.from({ length: 18 }, (_, index) => {
    const height = ui.wave ? 25 + ((index * 17) % 65) : 30;
    return height;
  });

  const workspaceSessionId = sessionState.sessionId ?? routeState?.sessionId ?? null;
  const hasAgentLine =
    sessionState.transcript.some((item) => item.speaker === "agent") || isAgentPartial;
  const openingFailed =
    !routeState?.sessionId &&
    !hasAgentLine &&
    sessionState.lastError !== null &&
    sessionState.lastError.recoverable &&
    sessionState.connection === "connected";

  return (
    <main className="wrap">
      <div>
        {sessionState.lowPowerWarning && (
          <div className="banner bad" role="alert">
            <div className="grow">
              <b>Low Power Mode is on.</b> Replies will be too slow for a conversation. Turn it
              off while plugged in: <code>sudo pmset -c lowpowermode 0</code>
            </div>
            <button
              className="btn"
              type="button"
              onClick={() => {
                void copyText("sudo pmset -c lowpowermode 0").then((ok) =>
                  showToast(ok ? "Copied" : "Select the text and copy it"),
                );
              }}
            >
              Copy command
            </button>
          </div>
        )}

        {sessionState.connection === "reconnecting" &&
          sessionState.closeCode !== WS_CLOSE_WARMING_UP && (
          <div className="banner warn" role="status" data-testid="reconnecting-banner">
            <div className="grow">
              <b>Reconnecting…</b> Holding the session for{" "}
              <span className="mono">{sessionState.graceRemainingS}</span> s. Your speech is
              being kept on this computer (up to 30 s) and will be sent when the link is back.
            </div>
          </div>
        )}

        {sessionState.restoring && (
          <div className="banner warn" role="status" data-testid="restoring-banner">
            <div className="grow">
              <b>Restoring the conversation…</b> The agent is catching up on{" "}
              {sessionState.restoringTurns ?? 0} earlier turns. You can start speaking; it will
              answer as soon as it is ready.
            </div>
          </div>
        )}

        {restore.status === "error" && (
          <div className="banner bad" role="alert" data-testid="resume-error">
            <div className="grow">{restore.message}</div>
            <button className="btn" type="button" onClick={() => navigate("/review")}>
              Back to sessions
            </button>
          </div>
        )}

        {openingFailed ? (
          <div className="banner bad" role="alert" data-testid="opening-failed-banner">
            <div className="grow">The agent didn&apos;t start speaking. Try again.</div>
            <button
              className="btn primary"
              type="button"
              disabled={retryingOpening}
              onClick={() => void handleRetryOpening()}
            >
              {retryingOpening ? "Retrying…" : "Try again"}
            </button>
          </div>
        ) : (
          sessionState.lastError && (
            <div className="banner bad" role="alert">
              <div className="grow">{formatSessionError(sessionState.lastError)}</div>
              {isModelsUnloadedError && <InlineLoadModelsButton />}
              {routeState?.sessionId && sessionState.connection === "closed" && (
                <button className="btn" type="button" onClick={() => navigate("/review")}>
                  Back to sessions
                </button>
              )}
            </div>
          )
        )}

        {micError && (
          <div className="banner warn" role="status">
            <div className="grow">{micError}</div>
          </div>
        )}
      </div>

      {sessionState.connection === "superseded" ? (
        <section className="card">
          <div className="stack">
            <span className="pill warn">Session open elsewhere</span>
            <h2>This session was opened in another tab</h2>
            <p className="dim">
              Only one tab can talk to a session at a time. This tab stopped without losing
              anything, and it will not reconnect on its own.
            </p>
            <div className="row">
              <button
                className="btn primary"
                type="button"
                onClick={() => clientRef.current?.takeOver()}
              >
                Take over in this tab
              </button>
              <span className="faint">Closes the other tab&apos;s connection.</span>
            </div>
          </div>
        </section>
      ) : (
        <>
          <SplitView storageKey="va.live.split">
            <section className="card" aria-label="Conversation">
              <div className="head">
                <div className="grow">
                  <div className="row" style={{ gap: 8 }}>
                    <div className="eyebrow">System design interview</div>
                    <span className="tag persona-badge" data-testid="live-persona">
                      <PersonaAvatar
                        persona={persona}
                        size={28}
                        decorative
                        speaking={isSpeaking}
                      />
                      <span>Interviewer: {personaLabel(persona)}</span>
                    </span>
                  </div>
                  <h1 style={{ fontSize: "1.25rem" }}>{topic}</h1>
                </div>
                <span className={`pill ${ui.cls}`} data-testid="state-pill">
                  {ui.pill}
                </span>
              </div>

              <InterviewClock
                syncedMs={sessionState.sessionMs}
                active={clockActive}
                timerSignals={sessionState.timerSignals}
              />

              <div
                className="log"
                ref={logRef}
                onScroll={handleLogScroll}
                role="log"
                aria-live="polite"
                aria-label="Transcript"
                tabIndex={0}
              >
                {sessionState.transcript.length === 0 &&
                  !sessionState.partial &&
                  sessionState.state !== "active_thinking" && (
                  <p className="dim" style={{ padding: "14px 0" }}>
                    {isIdle
                      ? "Press Connect to start the interview."
                      : openingFailed
                        ? "The agent didn't start speaking. Try again."
                        : "Waiting for speech. Start talking whenever you're ready."}
                  </p>
                )}

                {sessionState.transcript.map((turn, idx) => {
                  const isAgent = turn.speaker === "agent";
                  const isLatestFinalAgent =
                    isAgent &&
                    turn.status === "final" &&
                    idx === sessionState.transcript.length - 1;
                  return (
                    <div
                      key={turn.id}
                      className={`turn${isAgent ? " agent has-avatar" : ""}${
                        turn.status === "interrupted" ? " cut" : ""
                      }${isLatestFinalAgent ? " final-snap" : ""}`}
                    >
                      <div className="who">{isAgent ? "Agent" : "You"}</div>
                      {isAgent && (
                        <div className="turn-avatar">
                          <PersonaAvatar
                            persona={persona}
                            size={32}
                            speaking={isSpeaking && !sessionState.partial && isLatestFinalAgent}
                          />
                        </div>
                      )}
                      <div className="body">{turn.text}</div>
                      <div className="time">{formatClock(turn.sessionStartMs / 1000)}</div>
                      {turn.status === "interrupted" && (
                        <div className="meta">
                          <span className="pill warn plain">
                            Interrupted
                            {turn.playedMs !== undefined
                              ? `, you heard ${(turn.playedMs / 1000).toFixed(1)} s`
                              : ""}
                          </span>
                        </div>
                      )}
                    </div>
                  );
                })}

                {sessionState.partial && (
                  <div
                    className={`turn partial${isAgentPartial ? " agent has-avatar" : ""}`}
                    data-testid="live-partial"
                  >
                    <div className="who">
                      {isAgentPartial ? "Agent" : "You"}
                    </div>
                    {isAgentPartial && (
                      <div className="turn-avatar">
                        <PersonaAvatar persona={persona} size={32} speaking={isSpeaking} />
                      </div>
                    )}
                    <div className="body">
                      {isAgentPartial ? (
                        <>
                          {agentReveal.settledText}
                          {agentReveal.newestWord && (
                            <span className="reveal-word">{agentReveal.newestWord}</span>
                          )}
                          {agentReveal.isRevealing && (
                            <span className="agent-caret" aria-hidden="true" />
                          )}
                        </>
                      ) : (
                        <>
                          {sessionState.partial.text}
                          {sessionState.state === "active_listening" && <span className="caret" />}
                        </>
                      )}
                    </div>
                    <div className="time">live</div>
                    <div className="meta">
                      <span className="tag">Partial</span>
                    </div>
                  </div>
                )}

                {sessionState.state === "active_thinking" && (
                  <div className="turn agent has-avatar" data-testid="live-thinking">
                    <div className="who">Agent</div>
                    <div className="turn-avatar">
                      <PersonaAvatar persona={persona} size={32} />
                    </div>
                    <div className="body">
                      <span className="dots">
                        <span />
                        <span />
                        <span />
                      </span>
                    </div>
                  </div>
                )}
              </div>

              {confirmEnd && (
                <div
                  className="confirm"
                  ref={confirmRef}
                  onKeyDown={(event) => {
                    if (event.key === "Escape" && !ending) {
                      setConfirmEnd(false);
                    }
                  }}
                >
                  <span className="grow">
                    End this session? Your transcript, notes and diagram will be saved.
                  </span>
                  <button
                    className="btn danger"
                    type="button"
                    disabled={ending}
                    onClick={() => void handleConfirmEnd()}
                  >
                    {ending ? "Ending…" : "End session"}
                  </button>
                  <button
                    className="btn"
                    type="button"
                    disabled={ending}
                    onClick={() => setConfirmEnd(false)}
                  >
                    Keep going
                  </button>
                </div>
              )}

              <div className="dock">
                <div className="status">
                  {ui.meter && <MicMeter bus={micBusRef.current} active={ui.meter} />}
                  {ui.wave && (
                    <div className="wave" aria-hidden="true">
                      {waveBars.map((height, index) => (
                        <i key={index} style={{ height: `${height}%` }} />
                      ))}
                    </div>
                  )}
                  <div>
                    <div style={{ fontWeight: 500 }}>{ui.main}</div>
                    <div className="dim" style={{ fontSize: "0.8125rem" }}>
                      {ui.sub}
                    </div>
                  </div>
                </div>
                {isIdle ? (
                  <button
                    className="btn primary"
                    type="button"
                    onClick={() => {
                      if (clientRef.current) {
                        clientRef.current.takeOver();
                        if (!captureRef.current) {
                          void beginCapture(clientRef.current, selectedMic);
                        }
                      } else {
                        startSession();
                      }
                    }}
                  >
                    Connect
                  </button>
                ) : isPaused ? (
                  <button className="btn primary" type="button" onClick={handleResume}>
                    Resume
                  </button>
                ) : (
                  <button className="btn" type="button" onClick={handlePause}>
                    Pause
                  </button>
                )}
                <button
                  className="btn danger"
                  type="button"
                  disabled={ending}
                  onClick={() => setConfirmEnd(true)}
                >
                  {ending ? "Ending…" : "End session"}
                </button>
              </div>
            </section>

            <WorkspacePanel ref={workspaceRef} sessionId={workspaceSessionId} />
          </SplitView>

          <aside className="below">
            <section className="card">
              <h3 style={{ marginBottom: 12 }}>This session</h3>
              <dl className="kv">
                <dt>Mode</dt>
                <dd>System design</dd>
                <dt>Started</dt>
                <dd>{startedAt}</dd>
                <dt>Connection</dt>
                <dd>{sessionState.connection}</dd>
                <dt>Echo guard</dt>
                <dd>{headphones ? "Headphones, 100 ms" : "Speakers, 200 ms"}</dd>
              </dl>
            </section>

            <section className="card stack">
              <h3>Audio</h3>
              <label className="stack" style={{ gap: 6 }}>
                <span className="dim" style={{ fontSize: "0.8125rem" }}>
                  Microphone
                </span>
                <select
                  aria-label="Microphone"
                  value={selectedMic}
                  onChange={(event) => handleMicChange(event.target.value)}
                >
                  {mics.map((device) => (
                    <option key={device.deviceId} value={device.deviceId}>
                      {device.label}
                    </option>
                  ))}
                </select>
              </label>
              <label className="switch">
                <input
                  type="checkbox"
                  checked={headphones}
                  disabled={headphonesLocked}
                  onChange={(event) => handleHeadphonesChange(event.target.checked)}
                />
                {headphonesLocked
                  ? "Headphones mode (applies on reconnect)"
                  : "Headphones mode"}
              </label>
              <p className="faint" style={{ fontSize: "0.8125rem" }}>
                Off: the agent filters its own voice, so interrupting takes about 200 ms of speech.
                On: interrupts in about 100 ms. Use it only with headphones.
              </p>
            </section>
          </aside>
        </>
      )}

      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </main>
  );
}

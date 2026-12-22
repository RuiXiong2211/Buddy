import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { useApi } from "../api";
import { DEFAULT_PERSONA_ID, isPersonaId, personaLabel, type PersonaId } from "../api/personas";
import { listMicDevices, startMicCapture, type MicDeviceInfo } from "../audio/capture";
import { InlineLoadModelsButton, useModelsLoadedRetry } from "../components/InlineLoadModelsButton";
import { InterviewClock } from "../components/InterviewClock";
import { ConversationLog } from "../components/live/ConversationLog";
import { LiveSettings } from "../components/live/LiveSettings";
import { LiveConfirm, LiveHeader, type LiveQuestion } from "../components/live/LiveShell";
import { LowPowerBanner } from "../components/LowPowerBanner";
import { MicMeter, createMicLevelBus } from "../components/MicMeter";
import { PersonaAvatar } from "../components/PersonaAvatar";
import { SplitView } from "../components/resize";
import { WorkspacePanel, type WorkspacePanelHandle } from "../components/WorkspacePanel";
import { useLiveSession } from "../hooks/useLiveSession";
import { useResumeRestore } from "../hooks/useResumeRestore";
import { useSmoothReveal } from "../hooks/useSmoothReveal";
import { useToast } from "../hooks/useToast";
import {
  WS_CLOSE_WARMING_UP,
  formatSessionError,
  type SessionStateName,
} from "../protocol/messages";
import { SessionClient, type SessionSnapshot } from "../protocol/session-client";
import { errorMessage } from "../utils/errors";
import { defaultWsUrl } from "../utils/format";
import type { DrillRequest } from "../utils/drill";
import { restoredTranscript } from "../utils/restore";

interface LiveRouteState {
  topic?: string;
  persona?: PersonaId;
  headphones?: boolean;
  sessionId?: string;
  deviceId?: string;
  drill?: DrillRequest;
  autoStart?: boolean;
}

interface StateUi {
  cls: string;
  main: string;
  sub: string;
  meter?: boolean;
  wave?: boolean;
}

const STATE_UI: Record<string, StateUi> = {
  idle: { cls: "", main: "Ready", sub: "Connect microphone to begin." },
  active_listening: {
    cls: "accent",
    main: "Listening",
    sub: "Speak when you're ready.",
    meter: true,
  },
  active_thinking: { cls: "", main: "Thinking", sub: "Working on a reply." },
  active_speaking: {
    cls: "accent",
    main: "Speaking",
    sub: "Start talking to interrupt.",
    wave: true,
  },
  paused: { cls: "warn", main: "Paused", sub: "Nothing is being recorded." },
  disconnected_grace: {
    cls: "warn",
    main: "Reconnecting",
    sub: "Your speech is kept for up to 30 s.",
  },
  ended: { cls: "ok", main: "Ended", sub: "Session finished." },
};

const QUESTIONS: Record<"end" | "leave", LiveQuestion> = {
  end: {
    title: "End this interview?",
    detail: "Your transcript, notes and diagram are saved, then scored.",
    confirmLabel: "End session",
    cancelLabel: "Keep going",
    danger: true,
  },
  leave: {
    title: "Leave the interview?",
    detail: "It will be paused. You can resume it from Home.",
    confirmLabel: "Pause and leave",
    cancelLabel: "Keep going",
    danger: false,
  },
};

const WAVE_BARS = Array.from({ length: 18 }, (_, index) => 25 + ((index * 17) % 65));

function isActiveState(state: SessionStateName): boolean {
  return (
    state === "active_listening" || state === "active_thinking" || state === "active_speaking"
  );
}

function isReconnecting(session: SessionSnapshot): boolean {
  return session.connection === "reconnecting" && session.closeCode !== WS_CLOSE_WARMING_UP;
}

function emptyLogMessage(isIdle: boolean, openingFailed: boolean): string {
  if (isIdle) return "Press Connect to start the interview.";
  if (openingFailed) return "The agent didn't start speaking. Try again.";
  return "Waiting for speech. Start talking whenever you're ready.";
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
  const drill = routeState?.drill;
  const drillMinutes =
    drill?.minutes ?? (restore.status === "ready" ? restore.info.drillMinutes : undefined);
  const [headphones, setHeadphones] = useState<boolean>(Boolean(routeState?.headphones));
  const [mics, setMics] = useState<MicDeviceInfo[]>([
    { deviceId: "default", label: "MacBook Pro Microphone" },
  ]);
  const [selectedMic, setSelectedMic] = useState<string>(routeState?.deviceId || "default");
  const [micError, setMicError] = useState<string | null>(null);
  const [asking, setAsking] = useState<"end" | "leave" | null>(null);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [ending, setEnding] = useState(false);
  const [retryingOpening, setRetryingOpening] = useState(false);
  const { toast, showToast } = useToast();
  const [startedAt] = useState(() =>
    new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
  );
  const live = useLiveSession({
    mode: "system_design",
    sessionId: routeState?.sessionId,
    onMount: () => {
      if (shouldAutoStart && !routeState?.sessionId && !live.clientRef.current) startSession();
    },
  });
  const { sessionState, clientRef, captureRef, mountedRef } = live;

  const workspaceRef = useRef<WorkspacePanelHandle | null>(null);
  const settingsButtonRef = useRef<HTMLButtonElement | null>(null);
  const micBusRef = useRef(createMicLevelBus());

  useEffect(() => {
    let cancelled = false;
    void listMicDevices().then((devices) => {
      if (!cancelled && devices.length > 0) setMics(devices);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  const partial = sessionState.partial;
  const isAgentPartial = partial?.speaker === "agent";
  const agentReveal = useSmoothReveal({
    text: isAgentPartial ? partial.text : null,
    clauseMs: isAgentPartial ? partial.clauseMs : undefined,
    active: isAgentPartial,
    turnKey: isAgentPartial ? partial.turnId : undefined,
  });

  async function beginCapture(client: SessionClient, deviceId?: string) {
    const gen = live.nextCaptureGen();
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
          if (mountedRef.current) setMicError("Microphone disconnected. Session paused.");
        },
      });
      if (!live.isCurrentCapture(gen, client)) {
        await handle.stop();
        return;
      }
      if (client.getState().state === "paused") handle.setPaused(true);
      captureRef.current = handle;
      setMicError(null);
    } catch {
      if (live.isCurrentCapture(gen)) {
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
      ...(drill ? { modeConfig: { allow_repeat: true, drill } } : {}),
      ...(restore.status === "ready"
        ? {
            initialTranscript: restoredTranscript(restore.info),
            initialSessionMs: restore.info.activeDurationMs,
          }
        : {}),
    });
    live.attach(client);
    void beginCapture(client, selectedMic);
  }

  useEffect(() => {
    if (restore.status !== "ready") return;
    live.seedFromRestore(restore.info);
    if (shouldAutoStart && !clientRef.current) startSession();
  }, [restore.status]);

  function handlePause() {
    captureRef.current?.setPaused(true);
    clientRef.current?.pause();
    if (!clientRef.current) {
      live.setSessionState((prev) => ({ ...prev, state: "paused" }));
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

  function handleConnect() {
    const client = clientRef.current;
    if (!client) {
      startSession();
      return;
    }
    client.takeOver();
    if (!captureRef.current) void beginCapture(client, selectedMic);
  }

  async function handleConfirmEnd() {
    if (ending) return;
    setEnding(true);
    setAsking(null);
    try {
      await stopAndSave();
      const liveSessionId = await live.finishClient();
      navigate(liveSessionId ? `/review/system-design/${liveSessionId}` : "/review/system-design");
    } catch (err) {
      if (mountedRef.current) showToast(errorMessage(err, "Could not end session. Try again."));
    } finally {
      if (mountedRef.current) setEnding(false);
    }
  }

  async function stopAndSave() {
    await live.stopCapture();
    const workspace = workspaceRef.current;
    const knownSessionId = clientRef.current?.getState().sessionId ?? sessionState.sessionId;
    if (!knownSessionId || !workspace) return;
    await workspace.flushSave(await workspace.exportDiagramPng());
  }

  function handleLeave() {
    if (isIdle || sessionState.connection === "superseded") {
      navigate("/");
      return;
    }
    if (!ending) setAsking("leave");
  }

  async function handleConfirmLeave() {
    if (ending) return;
    setEnding(true);
    setAsking(null);
    try {
      await stopAndSave();
      await live.pauseClient();
      navigate("/");
    } catch (err) {
      if (mountedRef.current) showToast(errorMessage(err, "Could not save session. Try again."));
    } finally {
      if (mountedRef.current) setEnding(false);
    }
  }

  function closeSettings() {
    setSettingsOpen(false);
    settingsButtonRef.current?.focus();
  }

  async function handleRetryOpening() {
    if (retryingOpening || ending) return;
    setRetryingOpening(true);
    try {
      await live.stopCapture();
      const failedSessionId = await live.finishClient();
      if (failedSessionId) await api.deleteSession(failedSessionId).catch(() => undefined);
      if (mountedRef.current) startSession();
    } finally {
      if (mountedRef.current) setRetryingOpening(false);
    }
  }

  function handleHeadphonesChange(checked: boolean) {
    setHeadphones(checked);
    clientRef.current?.setHeadphones(checked);
  }

  function handleMicChange(nextDeviceId: string) {
    setSelectedMic(nextDeviceId);
    if (clientRef.current) void beginCapture(clientRef.current, nextDeviceId);
  }

  useModelsLoadedRetry(live.isModelsUnloadedError, () => {
    live.dropClient();
    startSession();
  });

  const reconnecting = isReconnecting(sessionState);
  const ui = STATE_UI[reconnecting ? "disconnected_grace" : sessionState.state] ?? STATE_UI.idle;
  const isPaused = sessionState.state === "paused";
  const isSpeaking = sessionState.state === "active_speaking";
  const isIdle =
    (sessionState.connection === "idle" || sessionState.connection === "closed") &&
    sessionState.state !== "ended" &&
    sessionState.state !== "paused";
  const clockActive =
    sessionState.connection !== "reconnecting" && isActiveState(sessionState.state);
  const headphonesLocked = sessionState.connection === "connected";
  const workspaceSessionId = sessionState.sessionId ?? routeState?.sessionId ?? null;
  const hasAgentLine =
    sessionState.transcript.some((item) => item.speaker === "agent") || isAgentPartial;
  const openingFailed =
    !routeState?.sessionId &&
    !hasAgentLine &&
    Boolean(sessionState.lastError?.recoverable) &&
    sessionState.connection === "connected";
  const canGoBack = Boolean(routeState?.sessionId) && sessionState.connection === "closed";

  return (
    <main className="live-shell">
      <LiveHeader title={topic} meta={drillMinutes ? "Practice drill" : "System design interview"} onLeave={handleLeave}>
        <InterviewClock
          syncedMs={sessionState.sessionMs}
          active={clockActive}
          timerSignals={sessionState.timerSignals}
          limitMinutes={drillMinutes}
        />
        <button
          className="btn"
          type="button"
          ref={settingsButtonRef}
          aria-expanded={settingsOpen}
          aria-controls="live-settings"
          onClick={() => setSettingsOpen((open) => !open)}
        >
          Settings
        </button>
      </LiveHeader>

      <div className="live-banners">
        {sessionState.lowPowerWarning && <LowPowerBanner onToast={showToast} />}

        {reconnecting && (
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

        {openingFailed && (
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
        )}

        {!openingFailed && sessionState.lastError && (
          <div className="banner bad" role="alert">
            <div className="grow">{formatSessionError(sessionState.lastError)}</div>
            {live.isModelsUnloadedError && <InlineLoadModelsButton />}
            {canGoBack && (
              <button className="btn" type="button" onClick={() => navigate("/review")}>
                Back to sessions
              </button>
            )}
          </div>
        )}

        {micError && (
          <div className="banner warn" role="status">
            <div className="grow">{micError}</div>
          </div>
        )}
      </div>

      {sessionState.connection === "superseded" ? (
        <div className="live-body">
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
        </div>
      ) : (
        <>
          <SplitView storageKey="va.live.split">
            <section className="live-talk" aria-label="Conversation">
              <ConversationLog
                session={sessionState}
                persona={persona}
                agentReveal={agentReveal}
                emptyMessage={emptyLogMessage(isIdle, openingFailed)}
              />
            </section>

            <WorkspacePanel ref={workspaceRef} sessionId={workspaceSessionId} />
          </SplitView>

          {asking ? (
            <LiveConfirm
              question={QUESTIONS[asking]}
              onConfirm={() => void (asking === "end" ? handleConfirmEnd() : handleConfirmLeave())}
              onCancel={() => setAsking(null)}
            />
          ) : (
            <div className="live-dock">
              <div className={`live-status ${ui.cls}`} data-testid="live-persona">
                <PersonaAvatar persona={persona} size={64} decorative speaking={isSpeaking} />
                <div>
                  <div className="live-state" data-testid="state-pill">
                    {ui.main}
                  </div>
                  <div className="dim small">{ui.sub}</div>
                  <div className="dim small">Interviewer: {personaLabel(persona)}</div>
                </div>
              </div>
              {ui.meter && <MicMeter bus={micBusRef.current} active />}
              {ui.wave && (
                <div className="wave" aria-hidden="true">
                  {WAVE_BARS.map((height, index) => (
                    <i key={index} style={{ height: `${height}%` }} />
                  ))}
                </div>
              )}
              {isIdle && (
                <button className="btn primary big" type="button" onClick={handleConnect}>
                  Connect
                </button>
              )}
              {!isIdle && isPaused && (
                <button className="btn primary big" type="button" onClick={handleResume}>
                  Resume
                </button>
              )}
              {!isIdle && !isPaused && (
                <button className="btn big" type="button" onClick={handlePause}>
                  Pause
                </button>
              )}
              <button
                className="btn danger big"
                type="button"
                disabled={ending}
                onClick={() => setAsking("end")}
              >
                {ending ? "Saving…" : "End session"}
              </button>
            </div>
          )}
        </>
      )}

      {settingsOpen && (
        <LiveSettings
          mics={mics}
          selectedMic={selectedMic}
          onMicChange={handleMicChange}
          headphones={headphones}
          headphonesLocked={headphonesLocked}
          onHeadphonesChange={handleHeadphonesChange}
          startedAt={startedAt}
          connection={sessionState.connection}
          onClose={closeSettings}
        />
      )}

      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </main>
  );
}

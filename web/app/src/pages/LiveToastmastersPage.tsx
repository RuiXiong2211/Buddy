import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router-dom";
import {
  DEFAULT_PERSONA_ID,
  isPersonaId,
  personaLabel,
  type PersonaId,
} from "../api/personas";
import type { ToastmastersPreset } from "../api/types";
import { startMicCapture, type MicCaptureHandle } from "../audio/capture";
import {
  CHIME_WARNING_TEXT,
  TOASTMASTERS_PRESETS,
  TimingChimePlayer,
} from "../audio/chimes";
import {
  InlineLoadModelsButton,
  useModelsLoadedRetry,
} from "../components/InlineLoadModelsButton";
import { PersonaAvatar } from "../components/PersonaAvatar";
import { useResumeRestore } from "../hooks/useResumeRestore";
import { useSmoothReveal } from "../hooks/useSmoothReveal";
import { WS_CLOSE_WARMING_UP, formatSessionError } from "../protocol/messages";
import { SessionClient, type SessionSnapshot } from "../protocol/session-client";
import { defaultWsUrl, formatMmSs } from "../utils/format";
import { restoredTranscript } from "../utils/restore";

interface ToastmastersRouteState {
  sessionId?: string;
  topic?: string;
  preset?: ToastmastersPreset;
  persona?: PersonaId;
  headphones?: boolean;
  timingChimes?: boolean;
  deviceId?: string;
  autoStart?: boolean;
}

const PRESETS = TOASTMASTERS_PRESETS;

const SIGNAL_LABELS: Record<string, [string, string, string]> = {
  none: ["Not yet", "Under time", "Keep going. The agent stays silent until you finish."],
  green: ["Green", "Green: minimum reached", "You are inside the window."],
  yellow: ["Yellow", "Yellow: wrap up soon", "The maximum is coming up."],
  red: ["Red", "Red: time is up", "Finish your point."],
  overtime: ["Over", "Overtime", "Past the grace period."],
};

function signalForElapsed(
  elapsedSeconds: number,
  preset: ToastmastersPreset,
  serverSignals: string[],
): string {
  if (serverSignals.includes("overtime")) return "overtime";
  if (serverSignals.includes("red")) return "red";
  if (serverSignals.includes("yellow")) return "yellow";
  if (serverSignals.includes("green")) return "green";
  const cfg = PRESETS[preset];
  if (elapsedSeconds >= cfg.over) return "overtime";
  if (elapsedSeconds >= cfg.red) return "red";
  if (elapsedSeconds >= cfg.yellow) return "yellow";
  if (elapsedSeconds >= cfg.green) return "green";
  return "none";
}

export function LiveToastmastersPage() {
  const location = useLocation();
  const navigate = useNavigate();
  const [searchParams] = useSearchParams();
  const routeState = (location.state as ToastmastersRouteState | null) ?? null;

  const wsUrl = searchParams.get("ws") || defaultWsUrl();
  const shouldAutoStart = Boolean(routeState?.autoStart || searchParams.get("ws"));
  const rawPersona = routeState?.persona ?? searchParams.get("persona");
  const persona: PersonaId = isPersonaId(rawPersona) ? rawPersona : DEFAULT_PERSONA_ID;

  const restore = useResumeRestore(routeState?.sessionId);
  const [title, setTitle] = useState(routeState?.topic || searchParams.get("topic") || "");
  const [preset, setPreset] = useState<ToastmastersPreset>(routeState?.preset ?? "tm_standard");
  const [timingChimes, setTimingChimes] = useState(Boolean(routeState?.timingChimes));
  const [showCaptions, setShowCaptions] = useState(false);
  const [speechFinished, setSpeechFinished] = useState(false);
  const [paused, setPaused] = useState(!shouldAutoStart);
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [ending, setEnding] = useState(false);
  const [micError, setMicError] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [sessionState, setSessionState] = useState<SessionSnapshot>({
    connection: "idle",
    sessionId: null,
    mode: "toastmasters",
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
    speechMetrics: null,
  });

  const clientRef = useRef<SessionClient | null>(null);
  const captureRef = useRef<MicCaptureHandle | null>(null);
  const chimesRef = useRef<TimingChimePlayer | null>(null);
  const unmountTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const mountedRef = useRef(true);
  const captureGenRef = useRef(0);

  if (!chimesRef.current) {
    chimesRef.current = new TimingChimePlayer();
  }

  function showToast(text: string) {
    setToast(text);
    setTimeout(() => {
      setToast((current) => (current === text ? null : current));
    }, 3000);
  }

  function connectSession() {
    if (clientRef.current) return;
    if (routeState?.sessionId && restore.status !== "ready") return;
    const cfg = PRESETS[preset];
    const client = new SessionClient({
      url: wsUrl,
      mode: "toastmasters",
      action: routeState?.sessionId ? "resume" : "new",
      sessionId: routeState?.sessionId,
      ...(restore.status === "ready"
        ? {
            initialTranscript: restoredTranscript(restore.info),
            initialSessionMs: restore.info.activeDurationMs,
          }
        : {}),
      headphones: Boolean(routeState?.headphones),
      topic: title.trim() || undefined,
      persona,
      modeConfig: {
        preset,
        target_min_s: cfg.green,
        target_mid_s: cfg.yellow,
        target_max_s: cfg.red,
        timing_chimes: timingChimes,
      },
    });
    clientRef.current = client;
    client.subscribe((snap) => {
      setSessionState(snap);
    });
    client.connect();
    const gen = ++captureGenRef.current;
    void startMicCapture({
      deviceId: routeState?.deviceId,
      onFrame(pcm16k, tsMs) {
        client.sendAudioFrame(pcm16k, tsMs);
      },
    })
      .then((handle) => {
        if (!mountedRef.current || captureGenRef.current !== gen || clientRef.current !== client) {
          void handle.stop();
          return;
        }
        captureRef.current = handle;
        setMicError(null);
      })
      .catch(() => {
        if (mountedRef.current && captureGenRef.current === gen) {
          setMicError("Microphone unavailable. Connected without live mic capture.");
        }
      });
  }

  useEffect(() => {
    mountedRef.current = true;
    if (unmountTimerRef.current !== null) {
      clearTimeout(unmountTimerRef.current);
      unmountTimerRef.current = null;
    }
    if (shouldAutoStart && !routeState?.sessionId && !clientRef.current) {
      connectSession();
    }
    return () => {
      unmountTimerRef.current = setTimeout(() => {
        unmountTimerRef.current = null;
        mountedRef.current = false;
        captureGenRef.current += 1;
        const capture = captureRef.current;
        captureRef.current = null;
        if (capture) void capture.stop();
        chimesRef.current?.close();
        chimesRef.current = null;
        const client = clientRef.current;
        clientRef.current = null;
        if (client) void client.endAndClose();
      }, 0);
    };
  }, []);

  useEffect(() => {
    if (restore.status !== "ready") return;
    const { info } = restore;
    const nextPreset = info.preset ?? preset;
    if (info.preset) setPreset(info.preset);
    if (typeof info.timingChimes === "boolean") setTimingChimes(info.timingChimes);
    const restoredSec = Math.floor(info.activeDurationMs / 1000);
    setElapsedSeconds(restoredSec);
    chimesRef.current?.reset();
    chimesRef.current?.seedElapsed(restoredSec, nextPreset);
    setSessionState((prev) =>
      prev.connection === "idle"
        ? {
            ...prev,
            transcript: restoredTranscript(info),
            sessionMs: info.activeDurationMs,
          }
        : prev,
    );
    if (shouldAutoStart && !clientRef.current) {
      connectSession();
    }
  }, [restore.status]);

  useEffect(() => {
    if (sessionState.speechEnded) setSpeechFinished(true);
  }, [sessionState.speechEnded]);

  useEffect(() => {
    if (speechFinished || paused || sessionState.connection !== "connected") return;
    const timer = setInterval(() => {
      setElapsedSeconds((prev) => prev + 1);
    }, 1000);
    return () => clearInterval(timer);
  }, [speechFinished, paused, sessionState.connection]);

  useEffect(() => {
    chimesRef.current?.checkAndPlay({
      elapsedSeconds,
      preset,
      enabled: timingChimes,
      active: !paused && !speechFinished && sessionState.connection === "connected",
      serverSignals: sessionState.timerSignals,
    });
  }, [
    elapsedSeconds,
    preset,
    timingChimes,
    paused,
    speechFinished,
    sessionState.connection,
    sessionState.timerSignals,
  ]);

  function handleFinishSpeech() {
    if (speechFinished) return;
    setPaused(true);
    captureRef.current?.setPaused(true);
    setSpeechFinished(true);
    clientRef.current?.finishSpeech();
  }

  function handleRetryEvaluation() {
    setPaused(true);
    captureRef.current?.setPaused(true);
    setSpeechFinished(true);
    clientRef.current?.finishSpeech();
  }

  function handleTogglePause() {
    const nextPaused = !paused;
    setPaused(nextPaused);
    captureRef.current?.setPaused(nextPaused);
    if (nextPaused) {
      clientRef.current?.pause();
    } else if (clientRef.current) {
      clientRef.current.resume();
    } else {
      connectSession();
    }
  }

  async function handleEndSession() {
    if (ending) return;
    setEnding(true);
    try {
      captureGenRef.current += 1;
      if (captureRef.current) {
        const capture = captureRef.current;
        captureRef.current = null;
        await capture.stop();
      }
      const liveSessionId = clientRef.current?.getState().sessionId ?? sessionState.sessionId;
      if (clientRef.current) {
        await clientRef.current.endAndWait();
        await clientRef.current.close();
        clientRef.current = null;
      }
      navigate(liveSessionId ? `/review/toastmasters/${liveSessionId}` : "/review/toastmasters");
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

  const isModelsUnloadedError =
    sessionState.lastError?.code === "models_unloaded" && sessionState.connection === "closed";

  useModelsLoadedRetry(isModelsUnloadedError, () => {
    const prev = clientRef.current;
    clientRef.current = null;
    if (prev) void prev.close();
    connectSession();
  });

  const cfg = PRESETS[preset];
  const parts = [cfg.green, cfg.yellow - cfg.green, cfg.red - cfg.yellow, cfg.over - cfg.red, cfg.end - cfg.over];
  const marks: Array<[number, string]> = [
    [cfg.green, "Green"],
    [cfg.yellow, "Yellow"],
    [cfg.red, "Red"],
    [cfg.over, "Over"],
  ];
  const signal = signalForElapsed(elapsedSeconds, preset, sessionState.timerSignals);
  const [lightWord, signalText, signalSub] = SIGNAL_LABELS[signal];
  const markerLeft = Math.min(100, (elapsedSeconds / cfg.end) * 100);
  const evalTurns = sessionState.transcript.filter((item) => item.speaker === "agent");
  const isAgentPartial = sessionState.partial?.speaker === "agent";
  const agentReveal = useSmoothReveal({
    text: isAgentPartial ? sessionState.partial!.text : null,
    clauseMs: isAgentPartial ? sessionState.partial!.clauseMs : undefined,
    active: isAgentPartial,
    turnKey: isAgentPartial ? sessionState.partial!.turnId : undefined,
  });
  const isEvaluating =
    sessionState.state === "evaluating" ||
    (speechFinished && sessionState.state === "active_thinking");
  const isSpeaking = sessionState.state === "active_speaking";
  const speechMetrics = sessionState.speechMetrics ?? null;
  const showEvaluationCard =
    !isEvaluating &&
    (speechFinished || isSpeaking || evalTurns.length > 0 || sessionState.lastInfo !== null);
  const showSpeechPhase = !isEvaluating && !showEvaluationCard;
  const setupLocked = sessionState.connection !== "idle";

  const metricsTiles = (
    <div className="tiles" data-testid="delivery-tiles">
      <div className="tile">
        <span className="v" data-testid="tile-wpm">
          {speechMetrics ? String(Math.round(speechMetrics.words_per_minute)) : "—"}
        </span>
        <span className="l">Words per minute</span>
      </div>
      <div className="tile">
        <span className="v" data-testid="tile-fillers">
          {speechMetrics ? String(speechMetrics.filler_total) : "—"}
        </span>
        <span className="l">
          {speechMetrics ? `Fillers (${speechMetrics.filler_per_minute}/min)` : "Fillers"}
        </span>
      </div>
      <div className="tile">
        <span className="v" data-testid="tile-pauses">
          {speechMetrics
            ? speechMetrics.pauses_measured && speechMetrics.long_pauses !== null
              ? String(speechMetrics.long_pauses)
              : "Not measured"
            : "—"}
        </span>
        <span className="l">Long pauses</span>
      </div>
    </div>
  );

  return (
    <main className="wrap stack">
      {sessionState.lowPowerWarning && (
        <div className="banner bad" role="alert">
          <div className="grow">
            <b>Low Power Mode is on.</b> Replies will be too slow for a conversation. Turn it off
            while plugged in: <code>sudo pmset -c lowpowermode 0</code>
          </div>
        </div>
      )}

      {sessionState.connection === "reconnecting" &&
        sessionState.closeCode !== WS_CLOSE_WARMING_UP && (
        <div className="banner warn" role="status">
          <div className="grow">
            <b>Reconnecting…</b> Your speech audio is buffered locally up to 30 s.
          </div>
        </div>
      )}

      {sessionState.restoring && (
        <div className="banner warn" role="status" data-testid="restoring-banner">
          <div className="grow">
            <b>Restoring the conversation…</b> The evaluator is catching up on{" "}
            {sessionState.restoringTurns ?? 0} earlier turns. You can keep speaking.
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

      {sessionState.lastError &&
        !(
          showEvaluationCard &&
          evalTurns.length === 0 &&
          !isAgentPartial &&
          sessionState.lastInfo === null
        ) && (
        <div className="banner bad" role="alert">
          <div className="grow">{formatSessionError(sessionState.lastError)}</div>
          {isModelsUnloadedError && <InlineLoadModelsButton />}
          {routeState?.sessionId && sessionState.connection === "closed" && (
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

      {sessionState.connection === "superseded" && (
        <div className="banner warn" role="alert">
          <div className="grow">
            <b>Session open elsewhere.</b> This session was opened in another tab and will not
            reconnect automatically.
          </div>
          <button
            className="btn primary"
            type="button"
            onClick={() => clientRef.current?.takeOver()}
          >
            Take over in this tab
          </button>
        </div>
      )}

      {showSpeechPhase && (
        <section className="card setup" aria-label="Speech setup">
          <div className="row" style={{ gap: 8, width: "100%" }}>
            <span className="eyebrow">Toastmasters speech</span>
            <span className="tag persona-badge" data-testid="live-persona">
              <PersonaAvatar persona={persona} size={28} decorative />
              <span>Evaluator: {personaLabel(persona)}</span>
            </span>
          </div>
          <input
            type="text"
            aria-label="Speech title"
            placeholder="Speech title (optional)"
            value={title}
            disabled={setupLocked}
            onChange={(event) => setTitle(event.target.value)}
          />
          <div className="seg" role="group" aria-label="Speech length">
            <button
              type="button"
              disabled={setupLocked}
              aria-pressed={preset === "tm_standard"}
              onClick={() => setPreset("tm_standard")}
            >
              Standard 5 to 7 min
            </button>
            <button
              type="button"
              disabled={setupLocked}
              aria-pressed={preset === "tm_topics"}
              onClick={() => setPreset("tm_topics")}
            >
              Table Topics 1 to 2 min
            </button>
          </div>
          <div className="stack" style={{ gap: 4 }} data-testid="live-timing-chimes">
            <label className="switch">
              <input type="checkbox" checked={timingChimes} disabled readOnly />
              Timing chimes: {timingChimes ? "On" : "Off"}
            </label>
            {timingChimes && (
              <span className="faint" style={{ fontSize: "0.8125rem" }}>
                {CHIME_WARNING_TEXT}
              </span>
            )}
          </div>
        </section>
      )}

      {showSpeechPhase && (
        <section className="card stack" aria-label="Timer">
          <div className="timer">
            <div className="light" data-signal={signal}>
              <span>{lightWord}</span>
            </div>
            <div className="stack" style={{ gap: 8 }}>
              <div className="readout" aria-label="Elapsed time">
                {formatMmSs(elapsedSeconds)}
              </div>
              <div style={{ fontWeight: 500 }}>{signalText}</div>
              <div className="dim" style={{ fontSize: "0.875rem" }}>
                {signalSub}
              </div>
            </div>
          </div>

          <div>
            <div className="track" aria-hidden="true">
              <i className="seg-under" style={{ width: `${(parts[0] / cfg.end) * 100}%` }} />
              <i className="seg-green" style={{ width: `${(parts[1] / cfg.end) * 100}%` }} />
              <i className="seg-yellow" style={{ width: `${(parts[2] / cfg.end) * 100}%` }} />
              <i className="seg-red" style={{ width: `${(parts[3] / cfg.end) * 100}%` }} />
              <i className="seg-over" style={{ width: `${(parts[4] / cfg.end) * 100}%` }} />
              <div className="head-marker" style={{ left: `calc(${markerLeft}% - 1px)` }} />
            </div>
            <div className="ticks" aria-hidden="true">
              {marks.map(([sec, label]) => (
                <span
                  key={sec}
                  className={label === "Over" ? "tick-over" : undefined}
                  style={{ left: `${(sec / cfg.end) * 100}%` }}
                >
                  {formatMmSs(sec).replace(/^0/, "")}
                </span>
              ))}
            </div>
          </div>

          {metricsTiles}

          <div className="row">
            <button
              className="btn primary big"
              type="button"
              onClick={handleFinishSpeech}
            >
              Finish speech
            </button>
            <button className="btn" type="button" onClick={handleTogglePause}>
              {paused ? "Start / Resume" : "Pause"}
            </button>
            <button
              className="btn danger"
              type="button"
              disabled={ending}
              onClick={() => void handleEndSession()}
            >
              {ending ? "Ending…" : "End session"}
            </button>
            <label className="switch" style={{ marginLeft: "auto" }}>
              <input
                type="checkbox"
                checked={showCaptions}
                onChange={(event) => setShowCaptions(event.target.checked)}
              />
              Show live captions
            </label>
          </div>

          {showCaptions && (
            <div className="captions" aria-live="off">
              {sessionState.partial?.text ||
                "Listening for speech… captions appear here as live partials."}
              <span className="caret" />
            </div>
          )}
        </section>
      )}

      {isEvaluating && (
        <section className="card stack" aria-live="polite">
          <div className="row">
            <h2>Evaluating…</h2>
            <span className="tag persona-badge" data-testid="live-persona">
              <PersonaAvatar persona={persona} size={28} decorative />
              <span>Evaluator: {personaLabel(persona)}</span>
            </span>
            <span className="pill accent">
              {Math.floor(elapsedSeconds / 60)}:{String(elapsedSeconds % 60).padStart(2, "0")}{" "}
              recorded
            </span>
          </div>
          {speechMetrics && metricsTiles}
          <p className="dim">Preparing your spoken Commend, Recommend, Commend evaluation.</p>
        </section>
      )}

      {showEvaluationCard && (
        <section className="card stack">
          <div className="row">
            <h2>Spoken evaluation</h2>
            <span className="tag persona-badge" data-testid="live-persona">
              <PersonaAvatar persona={persona} size={28} decorative speaking={isSpeaking} />
              <span>Evaluator: {personaLabel(persona)}</span>
            </span>
            {isSpeaking && <span className="pill accent">Speaking</span>}
            {isSpeaking && (
              <div className="wave" aria-hidden="true" style={{ marginLeft: "auto" }}>
                {Array.from({ length: 14 }, (_, index) => (
                  <i key={index} style={{ height: `${25 + ((index * 19) % 65)}%` }} />
                ))}
              </div>
            )}
          </div>
          {speechMetrics && metricsTiles}
          {evalTurns.length > 0 || isAgentPartial ? (
            <div className="crc">
              {evalTurns.map((turn, idx) => (
                <div key={turn.id} className="crc-turn">
                  <PersonaAvatar
                    persona={persona}
                    size={32}
                    speaking={isSpeaking && !isAgentPartial && idx === evalTurns.length - 1}
                  />
                  <p>{turn.text}</p>
                </div>
              ))}
              {isAgentPartial && (
                <div className="crc-turn">
                  <PersonaAvatar persona={persona} size={32} speaking={isSpeaking} />
                  <p data-testid="live-partial">
                    {agentReveal.settledText}
                    {agentReveal.newestWord && (
                      <span className="reveal-word">{agentReveal.newestWord}</span>
                    )}
                    {agentReveal.isRevealing && <span className="agent-caret" aria-hidden="true" />}
                  </p>
                </div>
              )}
            </div>
          ) : sessionState.lastInfo ? (
            <p>{sessionState.lastInfo.message}</p>
          ) : sessionState.lastError ? (
            <p role="alert">{formatSessionError(sessionState.lastError)}</p>
          ) : !clientRef.current ? (
            <p className="dim">No active session. Start a session to record a speech.</p>
          ) : (
            <p className="dim">Waiting for server response…</p>
          )}
          <div className="row">
            {sessionState.lastError &&
              !sessionState.speechEvalDelivered &&
              sessionState.connection === "connected" && (
                <button
                  className="btn"
                  type="button"
                  disabled={ending}
                  onClick={handleRetryEvaluation}
                >
                  Try the evaluation again
                </button>
              )}
            <button
              className="btn primary"
              type="button"
              disabled={ending}
              onClick={() => void handleEndSession()}
            >
              {ending ? "Ending…" : "End session and open review"}
            </button>
          </div>
        </section>
      )}

      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </main>
  );
}

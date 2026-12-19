import { useEffect, useRef, useState } from "react";
import { useLocation, useNavigate, useSearchParams } from "react-router-dom";
import { DEFAULT_PERSONA_ID, isPersonaId, personaLabel, type PersonaId } from "../api/personas";
import type { ToastmastersPreset } from "../api/types";
import { startMicCapture } from "../audio/capture";
import { CHIME_WARNING_TEXT, TOASTMASTERS_PRESETS, TimingChimePlayer } from "../audio/chimes";
import { InlineLoadModelsButton, useModelsLoadedRetry } from "../components/InlineLoadModelsButton";
import { RevealText } from "../components/live/ConversationLog";
import { DeliveryTiles, SpeechTrack } from "../components/live/ToastmastersPanels";
import { LowPowerBanner } from "../components/LowPowerBanner";
import { PersonaAvatar } from "../components/PersonaAvatar";
import { TimingLight, type TimingSignal } from "../components/TimingLight";
import { useLiveSession } from "../hooks/useLiveSession";
import { useResumeRestore } from "../hooks/useResumeRestore";
import { useSmoothReveal } from "../hooks/useSmoothReveal";
import { useToast } from "../hooks/useToast";
import { WS_CLOSE_WARMING_UP, formatSessionError } from "../protocol/messages";
import { SessionClient, type SessionSnapshot } from "../protocol/session-client";
import { errorMessage } from "../utils/errors";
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
const SIGNAL_ORDER: Array<Exclude<TimingSignal, "none">> = ["overtime", "red", "yellow", "green"];
const EVAL_WAVE_BARS = Array.from({ length: 14 }, (_, index) => 25 + ((index * 19) % 65));

export function signalForElapsed(
  elapsedSeconds: number,
  preset: ToastmastersPreset,
  serverSignals: string[],
): TimingSignal {
  const fromServer = SIGNAL_ORDER.find((signal) => serverSignals.includes(signal));
  if (fromServer) return fromServer;
  const cfg = PRESETS[preset];
  const thresholds: Record<Exclude<TimingSignal, "none">, number> = {
    overtime: cfg.over,
    red: cfg.red,
    yellow: cfg.yellow,
    green: cfg.green,
  };
  return SIGNAL_ORDER.find((signal) => elapsedSeconds >= thresholds[signal]) ?? "none";
}

function EvaluatorBadge({ persona, speaking }: { persona: PersonaId; speaking?: boolean }) {
  return (
    <span className="tag persona-badge" data-testid="live-persona">
      <PersonaAvatar persona={persona} size={28} decorative speaking={speaking} />
      <span>Evaluator: {personaLabel(persona)}</span>
    </span>
  );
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
  const { toast, showToast } = useToast();
  const chimesRef = useRef<TimingChimePlayer | null>(null);
  if (!chimesRef.current) chimesRef.current = new TimingChimePlayer();

  const live = useLiveSession({
    mode: "toastmasters",
    onMount: () => {
      if (shouldAutoStart && !routeState?.sessionId && !live.clientRef.current) connectSession();
    },
    onTeardown: () => {
      chimesRef.current?.close();
      chimesRef.current = null;
    },
  });
  const { sessionState, clientRef, captureRef, mountedRef } = live;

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
    live.attach(client);
    const gen = live.nextCaptureGen();
    void startMicCapture({
      deviceId: routeState?.deviceId,
      onFrame(pcm16k, tsMs) {
        client.sendAudioFrame(pcm16k, tsMs);
      },
    })
      .then((handle) => {
        if (!live.isCurrentCapture(gen, client)) {
          void handle.stop();
          return;
        }
        captureRef.current = handle;
        setMicError(null);
      })
      .catch(() => {
        if (live.isCurrentCapture(gen)) {
          setMicError("Microphone unavailable. Connected without live mic capture.");
        }
      });
  }

  useEffect(() => {
    if (restore.status !== "ready") return;
    const { info } = restore;
    if (info.preset) setPreset(info.preset);
    if (typeof info.timingChimes === "boolean") setTimingChimes(info.timingChimes);
    const restoredSec = Math.floor(info.activeDurationMs / 1000);
    setElapsedSeconds(restoredSec);
    chimesRef.current?.reset();
    chimesRef.current?.seedElapsed(restoredSec, info.preset ?? preset);
    live.seedFromRestore(info);
    if (shouldAutoStart && !clientRef.current) connectSession();
  }, [restore.status]);

  useEffect(() => {
    if (sessionState.speechEnded) setSpeechFinished(true);
  }, [sessionState.speechEnded]);

  const timerRunning = !speechFinished && !paused && sessionState.connection === "connected";

  useEffect(() => {
    if (!timerRunning) return;
    const timer = setInterval(() => setElapsedSeconds((prev) => prev + 1), 1000);
    return () => clearInterval(timer);
  }, [timerRunning]);

  useEffect(() => {
    chimesRef.current?.checkAndPlay({
      elapsedSeconds,
      preset,
      enabled: timingChimes,
      active: timerRunning,
      serverSignals: sessionState.timerSignals,
    });
  }, [elapsedSeconds, preset, timingChimes, timerRunning, sessionState.timerSignals]);

  function requestEvaluation() {
    setPaused(true);
    captureRef.current?.setPaused(true);
    setSpeechFinished(true);
    clientRef.current?.finishSpeech();
  }

  function handleFinishSpeech() {
    if (!speechFinished) requestEvaluation();
  }

  function handleTogglePause() {
    const nextPaused = !paused;
    setPaused(nextPaused);
    captureRef.current?.setPaused(nextPaused);
    if (nextPaused) clientRef.current?.pause();
    else if (clientRef.current) clientRef.current.resume();
    else connectSession();
  }

  async function handleEndSession() {
    if (ending) return;
    setEnding(true);
    try {
      await live.stopCapture();
      const liveSessionId = await live.finishClient();
      navigate(liveSessionId ? `/review/toastmasters/${liveSessionId}` : "/review/toastmasters");
    } catch (err) {
      if (mountedRef.current) showToast(errorMessage(err, "Could not end session. Try again."));
    } finally {
      if (mountedRef.current) setEnding(false);
    }
  }

  useModelsLoadedRetry(live.isModelsUnloadedError, () => {
    live.dropClient();
    connectSession();
  });

  const cfg = PRESETS[preset];
  const signal = signalForElapsed(elapsedSeconds, preset, sessionState.timerSignals);
  const evalTurns = sessionState.transcript.filter((item) => item.speaker === "agent");
  const partial = sessionState.partial;
  const isAgentPartial = partial?.speaker === "agent";
  const agentReveal = useSmoothReveal({
    text: isAgentPartial ? partial.text : null,
    clauseMs: isAgentPartial ? partial.clauseMs : undefined,
    active: isAgentPartial,
    turnKey: isAgentPartial ? partial.turnId : undefined,
  });
  const isEvaluating =
    sessionState.state === "evaluating" ||
    (speechFinished && sessionState.state === "active_thinking");
  const isSpeaking = sessionState.state === "active_speaking";
  const speechMetrics = sessionState.speechMetrics ?? null;
  const hasEvaluation = evalTurns.length > 0 || isAgentPartial;
  const showEvaluationCard =
    !isEvaluating &&
    (speechFinished || isSpeaking || evalTurns.length > 0 || sessionState.lastInfo !== null);
  const showSpeechPhase = !isEvaluating && !showEvaluationCard;
  const setupLocked = sessionState.connection !== "idle";
  const errorShownInCard =
    showEvaluationCard && !hasEvaluation && sessionState.lastInfo === null;
  const canGoBack = Boolean(routeState?.sessionId) && sessionState.connection === "closed";
  const tiles = speechMetrics && <DeliveryTiles metrics={speechMetrics} />;

  return (
    <main className="wrap stack">
      {sessionState.lowPowerWarning && <LowPowerBanner onToast={showToast} />}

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

      {sessionState.lastError && !errorShownInCard && (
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
          <div className="row gap-8 full-width">
            <span className="eyebrow">Toastmasters speech</span>
            <EvaluatorBadge persona={persona} />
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
          <div className="stack gap-4" data-testid="live-timing-chimes">
            <label className="switch">
              <input type="checkbox" checked={timingChimes} disabled readOnly />
              Timing chimes: {timingChimes ? "On" : "Off"}
            </label>
            {timingChimes && <span className="faint small">{CHIME_WARNING_TEXT}</span>}
          </div>
        </section>
      )}

      {showSpeechPhase && (
        <section className="card stack" aria-label="Timer">
          <TimingLight signal={signal} elapsedSeconds={elapsedSeconds} cfg={cfg} />
          <SpeechTrack cfg={cfg} elapsedSeconds={elapsedSeconds} />
          {tiles}
          <div className="row">
            <button className="btn primary big" type="button" onClick={handleFinishSpeech}>
              Finish speech
            </button>
            <button className="btn" type="button" onClick={handleTogglePause}>
              {paused ? "Resume" : "Pause"}
            </button>
            <button
              className="btn danger"
              type="button"
              disabled={ending}
              onClick={() => void handleEndSession()}
            >
              {ending ? "Ending…" : "End session"}
            </button>
            <label className="switch push-right">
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
              {partial?.text || "Listening for speech… captions appear here as live partials."}
              <span className="caret" />
            </div>
          )}
        </section>
      )}

      {isEvaluating && (
        <section className="card stack" aria-live="polite">
          <div className="row">
            <h2>Evaluating…</h2>
            <EvaluatorBadge persona={persona} />
            <span className="pill accent">
              {formatMmSs(elapsedSeconds).replace(/^0/, "")} recorded
            </span>
          </div>
          {tiles}
          <p className="dim">Preparing your spoken Commend, Recommend, Commend evaluation.</p>
        </section>
      )}

      {showEvaluationCard && (
        <section className="card stack">
          <div className="row">
            <h2>Spoken evaluation</h2>
            <EvaluatorBadge persona={persona} speaking={isSpeaking} />
            {isSpeaking && <span className="pill accent">Speaking</span>}
            {isSpeaking && (
              <div className="wave push-right" aria-hidden="true">
                {EVAL_WAVE_BARS.map((height, index) => (
                  <i key={index} style={{ height: `${height}%` }} />
                ))}
              </div>
            )}
          </div>
          {tiles}
          {hasEvaluation ? (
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
                    <RevealText reveal={agentReveal} />
                  </p>
                </div>
              )}
            </div>
          ) : (
            <EvaluationPlaceholder session={sessionState} hasClient={Boolean(clientRef.current)} />
          )}
          <div className="row">
            {sessionState.lastError &&
              !sessionState.speechEvalDelivered &&
              sessionState.connection === "connected" && (
                <button
                  className="btn"
                  type="button"
                  disabled={ending}
                  onClick={requestEvaluation}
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

function EvaluationPlaceholder({
  session,
  hasClient,
}: {
  session: SessionSnapshot;
  hasClient: boolean;
}) {
  if (session.lastInfo) return <p>{session.lastInfo.message}</p>;
  if (session.lastError) return <p role="alert">{formatSessionError(session.lastError)}</p>;
  if (!hasClient) return <p className="dim">No active session. Start a session to record a speech.</p>;
  return <p className="dim">Waiting for server response…</p>;
}

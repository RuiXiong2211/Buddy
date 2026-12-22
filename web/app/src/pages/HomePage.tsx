import { useEffect, useRef, useState } from "react";
import { useNavigate } from "react-router-dom";
import {
  loadStoredPersona,
  saveStoredPersona,
  useApi,
  type PersonaId,
  type ToastmastersPreset,
} from "../api";
import { CHIME_WARNING_TEXT } from "../audio/chimes";
import { HomeBanners } from "../components/home/HomeBanners";
import { HomeSideCards } from "../components/home/HomeSideCards";
import { PersonaChips } from "../components/home/PersonaChips";
import { ReadinessDetails } from "../components/home/ReadinessDetails";
import { ReadinessPill } from "../components/home/ReadinessPill";
import {
  CHECKING_TOPIC,
  REPEATED_TOPIC,
  computeReadiness,
  readinessSummary,
  startBlockReason,
} from "../components/home/readiness";
import { TopicPicker } from "../components/home/TopicPicker";
import { useHealthRefresh, useHomeData } from "../hooks/useHomeData";
import { useHomeTopic, type HomeTopic } from "../hooks/useHomeTopic";
import { useMicCheck } from "../hooks/useMicCheck";
import { useModels } from "../hooks/useModelsStatus";
import { usePersonaPreview } from "../hooks/usePersonaPreview";
import { useToast } from "../hooks/useToast";
import type { SessionMode } from "../protocol/messages";
import { loadHomePrefs, saveHomePrefs } from "../utils/home-prefs";
import "../styles/home.css";

const FALLBACK_NOTES: Record<string, string> = {
  live_session: "Using the built-in list while a session is live",
  warming_up: "Using the built-in list while models warm up",
};

function topicLabelFor(mode: SessionMode, preset: ToastmastersPreset): string {
  if (mode !== "toastmasters") return "Topic";
  return preset === "tm_topics" ? "Table Topics prompt" : "Speech title";
}

export function HomePage() {
  const api = useApi();
  const navigate = useNavigate();
  const models = useModels();
  const { toast, showToast } = useToast();
  const { health, sessions, sessionsFailed, loadHealth, loadSessions } = useHomeData(api);
  const [saved] = useState(loadHomePrefs);
  const mic = useMicCheck(saved.deviceId);
  const personaPreview = usePersonaPreview(api, showToast);

  const [mode, setMode] = useState<SessionMode>(saved.mode);
  const [preset, setPreset] = useState<ToastmastersPreset>(saved.preset);
  const [persona, setPersona] = useState<PersonaId>(() => loadStoredPersona());
  const [headphones, setHeadphones] = useState(saved.headphones);
  const [timingChimes, setTimingChimes] = useState(saved.timingChimes);
  const [readinessOpen, setReadinessOpen] = useState(false);
  const [topicHint, setTopicHint] = useState(false);
  const [startAttempted, setStartAttempted] = useState(false);
  const [pendingStart, setPendingStart] = useState(false);
  const topicInputRef = useRef<HTMLInputElement | null>(null);
  const prevModelsStateRef = useRef(models.status?.state);
  const topic = useHomeTopic(api, mode, preset);

  const readiness = computeReadiness(health, models.status);
  const summary = readinessSummary(readiness, health, mic.permission);
  const blockReason = startBlockReason(
    readiness,
    health,
    mic.permission,
    topic.check,
    topic.checking,
  );
  const readinessProblem = !readiness.ready || mic.permission === "denied";
  useHealthRefresh(loadHealth, readiness.ready);

  useEffect(() => {
    models.setHealthReady(readiness.ready);
  }, [models.setHealthReady, readiness.ready]);

  useEffect(() => {
    const current = models.status?.state;
    if (prevModelsStateRef.current !== undefined && prevModelsStateRef.current !== current) {
      loadHealth();
    }
    prevModelsStateRef.current = current;
  }, [models.status?.state, loadHealth]);

  useEffect(() => {
    if (readinessProblem) setReadinessOpen(true);
  }, [readinessProblem]);

  useEffect(() => {
    if (!pendingStart || blockReason === CHECKING_TOPIC) return;
    setPendingStart(false);
    if (!blockReason) startSession();
  });

  useEffect(() => {
    if (!blockReason) setStartAttempted(false);
  }, [blockReason]);

  useEffect(() => {
    const deviceId = mic.selectedMic === "default" ? saved.deviceId : mic.selectedMic;
    saveHomePrefs({ mode, preset, headphones, timingChimes, deviceId });
  }, [mode, preset, headphones, timingChimes, mic.selectedMic, saved.deviceId]);

  function selectMode(next: SessionMode) {
    topic.reset();
    setMode(next);
  }

  function selectPreset(next: ToastmastersPreset) {
    topic.reset();
    setPreset(next);
  }

  function selectPersona(next: PersonaId) {
    setPersona(next);
    saveStoredPersona(next);
  }

  function handleStart() {
    if (!topic.topic.trim()) {
      setTopicHint(true);
      setStartAttempted(false);
      topicInputRef.current?.focus();
      return;
    }
    setStartAttempted(true);
    if (blockReason === CHECKING_TOPIC) {
      setPendingStart(true);
      return;
    }
    if (blockReason === REPEATED_TOPIC) {
      topicInputRef.current?.focus();
      return;
    }
    if (!blockReason) startSession();
  }

  function startSession() {
    personaPreview.stop();
    mic.stop();
    const toastmasters = mode === "toastmasters";
    navigate(toastmasters ? "/live/toastmasters" : "/live/system-design", {
      state: {
        topic: topic.topic.trim(),
        preset,
        persona: toastmasters ? "neutral" : persona,
        headphones,
        timingChimes: toastmasters ? timingChimes : false,
        deviceId: mic.selectedMic === "default" ? undefined : mic.selectedMic,
        autoStart: true,
      },
    });
  }

  function retryServer() {
    loadHealth();
    loadSessions();
    showToast("Retrying…");
  }

  const startMessage = startAttempted && blockReason !== REPEATED_TOPIC ? blockReason : null;
  const fallbackNote = topic.fallbackReason ? FALLBACK_NOTES[topic.fallbackReason] : undefined;
  const modeCount = sessions.filter((session) => session.mode === mode).length;

  return (
    <main className="wrap stack home-page">
      <HomeBanners
        health={health}
        readiness={readiness}
        models={models}
        onRetry={retryServer}
        onToast={showToast}
      />

      <div className="home-ready-row">
        <ReadinessPill
          open={readinessOpen}
          tone={summary.tone}
          label={summary.label}
          onToggle={() => setReadinessOpen((open) => !open)}
        />
        <span className="faint home-local-note">
          A personal tool for practising out loud. Everything runs on this computer.
        </span>
      </div>

      {readinessOpen && (
        <ReadinessDetails
          health={health}
          modelsReady={readiness.modelsReady}
          models={models}
          mic={mic}
          headphones={headphones}
          onHeadphonesChange={setHeadphones}
        />
      )}

      <div className="home-grid">
        <section className="card home-main stack" aria-labelledby="start-h">
          <h1 id="start-h">What are we practising?</h1>

          <div className="seg home-mode-seg" role="group" aria-label="Practice mode">
            <button
              type="button"
              aria-pressed={mode === "system_design"}
              onClick={() => selectMode("system_design")}
            >
              System design interview
            </button>
            <button
              type="button"
              aria-pressed={mode === "toastmasters"}
              onClick={() => selectMode("toastmasters")}
            >
              Toastmasters speech
            </button>
          </div>

          <TopicPicker
            label={topicLabelFor(mode, preset)}
            topic={topic}
            inputRef={topicInputRef}
            showHint={topicHint}
            onEdited={() => setTopicHint(false)}
          />

          {mode === "toastmasters" ? (
            <ToastmastersOptions
              preset={preset}
              onPreset={selectPreset}
              timingChimes={timingChimes}
              onTimingChimes={setTimingChimes}
            />
          ) : (
            <PersonaChips
              persona={persona}
              previewing={personaPreview.previewing}
              canPreview={personaPreview.canPreview}
              onSelect={selectPersona}
              onPreview={(id) => void personaPreview.preview(id)}
            />
          )}

          <div className="home-start-row">
            <button className="btn primary big" type="button" onClick={handleStart}>
              Start session
            </button>
            {mode === "system_design" && !startMessage && (
              <span className="dim small">Up to 1 hour</span>
            )}
            {startMessage && (
              <span className="home-inline-msg" role="alert">
                {startMessage}
              </span>
            )}
          </div>

          {fallbackNote && (
            <div className="faint small" role="status">
              {fallbackNote}
            </div>
          )}

          <TopicStatus topic={topic} modeCount={sessionsFailed ? null : modeCount} />
        </section>

        <HomeSideCards sessions={sessions} />
      </div>

      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </main>
  );
}

interface ToastmastersOptionsProps {
  preset: ToastmastersPreset;
  onPreset: (preset: ToastmastersPreset) => void;
  timingChimes: boolean;
  onTimingChimes: (value: boolean) => void;
}

function ToastmastersOptions({
  preset,
  onPreset,
  timingChimes,
  onTimingChimes,
}: ToastmastersOptionsProps) {
  return (
    <div className="stack gap-8">
      <div className="seg align-start" role="group" aria-label="Speech length">
        <button
          type="button"
          aria-pressed={preset === "tm_standard"}
          onClick={() => onPreset("tm_standard")}
        >
          Standard 5 to 7 min
        </button>
        <button
          type="button"
          aria-pressed={preset === "tm_topics"}
          onClick={() => onPreset("tm_topics")}
        >
          Table Topics 1 to 2 min
        </button>
      </div>
      <div className="stack gap-4">
        <label className="switch">
          <input
            type="checkbox"
            checked={timingChimes}
            onChange={(event) => onTimingChimes(event.target.checked)}
          />
          Timing chimes (yellow, red, overtime)
        </label>
        <span className="faint small">{CHIME_WARNING_TEXT}</span>
      </div>
    </div>
  );
}

function TopicStatus({ topic, modeCount }: { topic: HomeTopic; modeCount: number | null }) {
  if (!topic.check.ok) {
    return (
      <div className="banner warn flush" role="alert">
        <div className="grow">You already did this on {topic.check.when}. Pick a different one.</div>
      </div>
    );
  }
  if (topic.genError) {
    return (
      <div className="banner warn flush" role="alert">
        <div className="grow">{topic.genError}</div>
      </div>
    );
  }
  return (
    <div className="faint small" aria-live="polite">
      Topics you have already done are never repeated.
      {modeCount !== null && ` ${modeCount} done so far in this mode.`}
    </div>
  );
}

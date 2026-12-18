import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { ResumeSessionLink } from "../components/ResumeSessionLink";
import {
  PERSONAS,
  loadStoredPersona,
  saveStoredPersona,
  useApi,
  type CheckTopicResponse,
  type PersonaId,
  type SessionListItem,
  type SystemHealth,
  type ToastmastersPreset,
  type TopicFallbackReason,
  type TopicSource,
} from "../api";
import {
  checkMicPermission,
  listMicDevices,
  requestMicAccess,
  type MicDeviceInfo,
  type MicPermissionState,
} from "../audio/capture";
import { CHIME_WARNING_TEXT } from "../audio/chimes";
import { HighlightText } from "../components/HighlightText";
import { ImportSessionButton } from "../components/ImportSessionButton";
import { PersonaAvatar } from "../components/PersonaAvatar";
import { SnippetHighlight } from "../components/SnippetHighlight";
import { useModels } from "../hooks/useModelsStatus";
import { searchHitHref, useSessionSearch } from "../hooks/useSessionSearch";
import type { SessionMode } from "../protocol/messages";
import { copyText } from "../utils/format";

export const HEALTH_POLL_NOT_READY_MS = 3000;
export const HEALTH_POLL_READY_MS = 15000;

const DEFAULT_MICS: MicDeviceInfo[] = [
  { deviceId: "default", label: "MacBook Pro Microphone" },
];

const IDLE_UNLOAD_OPTIONS: Array<{ value: number; label: string }> = [
  { value: 0, label: "Never" },
  { value: 300, label: "5 min" },
  { value: 900, label: "15 min" },
  { value: 1800, label: "30 min" },
  { value: 3600, label: "60 min" },
];

function isAbortError(err: unknown): boolean {
  return err instanceof DOMException && err.name === "AbortError";
}

function readinessBadgeFor(
  ready: boolean,
  health: SystemHealth,
  effectiveModelsState: string | undefined,
  analysisRunning: boolean,
): { cls: string; label: string } {
  if (ready) return { cls: "pill ok", label: "Ready" };
  if (health.lowPowerMode || !health.databaseRunning) {
    return { cls: "pill bad", label: "Needs attention" };
  }
  if (analysisRunning) return { cls: "pill warn", label: "Image analysis running" };
  if (effectiveModelsState === "unloaded") return { cls: "pill warn", label: "Models unloaded" };
  if (effectiveModelsState === "loading") return { cls: "pill warn", label: "Loading models" };
  if (effectiveModelsState === "unloading") return { cls: "pill warn", label: "Unloading" };
  return { cls: "pill warn", label: "Starting up" };
}

export function HomePage() {
  const api = useApi();
  const navigate = useNavigate();
  const models = useModels();

  const [mode, setMode] = useState<SessionMode>("system_design");
  const [preset, setPreset] = useState<ToastmastersPreset>("tm_standard");
  const [persona, setPersona] = useState<PersonaId>(() => loadStoredPersona());
  const [previewingPersona, setPreviewingPersona] = useState<PersonaId | null>(null);
  const [topic, setTopic] = useState("");
  const [theme, setTheme] = useState("");
  const [generating, setGenerating] = useState(false);
  const [genError, setGenError] = useState<string | null>(null);
  const [topicSource, setTopicSource] = useState<TopicSource>("model");
  const [fallbackReason, setFallbackReason] = useState<TopicFallbackReason | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [loadingSuggestions, setLoadingSuggestions] = useState(false);
  const [topicCheck, setTopicCheck] = useState<CheckTopicResponse>({ ok: true });
  const [checkingTopic, setCheckingTopic] = useState(false);
  const [headphones, setHeadphones] = useState(false);
  const [timingChimes, setTimingChimes] = useState(false);

  const [health, setHealth] = useState<SystemHealth>({
    lowPowerMode: false,
    databaseRunning: true,
    modelsReady: true,
    modelsLoaded: "Checking…",
    memoryFree: "Local",
    diskFree: "Local disk",
  });
  const [sessions, setSessions] = useState<SessionListItem[]>([]);
  const [sessionsError, setSessionsError] = useState<string | null>(null);
  const [searchQuery, setSearchQuery] = useState("");
  const [filterMode, setFilterMode] = useState<"all" | SessionMode>("all");

  const [mics, setMics] = useState<MicDeviceInfo[]>(DEFAULT_MICS);
  const [selectedMic, setSelectedMic] = useState("default");
  const [micPermission, setMicPermission] = useState<MicPermissionState>("prompt");
  const [micMessage, setMicMessage] = useState("Click Check mic to test your microphone.");
  const [micLevel, setMicLevel] = useState(0);
  const [checkingMic, setCheckingMic] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  const checkSeqRef = useRef(0);
  const genSeqRef = useRef(0);
  const suggestSeqRef = useRef(0);
  const mountedRef = useRef(true);
  const abortRef = useRef<AbortController | null>(null);
  const healthInFlightRef = useRef(false);
  const stopPreviewRef = useRef<(() => void) | null>(null);
  const stopMicCheckRef = useRef<(() => void) | null>(null);

  const stopPreviewAudio = useCallback(() => {
    const stop = stopPreviewRef.current;
    stopPreviewRef.current = null;
    stop?.();
  }, []);

  const stopMicCheck = useCallback(() => {
    const stop = stopMicCheckRef.current;
    stopMicCheckRef.current = null;
    stop?.();
  }, []);

  function showToast(message: string) {
    setToast(message);
    setTimeout(() => {
      setToast((current) => (current === message ? null : current));
    }, 3000);
  }

  const loadSessions = useCallback(() => {
    setSessionsError(null);
    void api
      .listSessions(undefined, { signal: abortRef.current?.signal })
      .then((list) => {
        if (!mountedRef.current) return;
        setSessions(list);
      })
      .catch((err) => {
        if (!mountedRef.current || isAbortError(err)) return;
        setSessionsError(err instanceof Error ? err.message : "Could not load past sessions.");
      });
  }, [api]);

  const loadHealth = useCallback(() => {
    if (healthInFlightRef.current) return;
    healthInFlightRef.current = true;
    void api
      .getHealth({ signal: abortRef.current?.signal })
      .then((nextHealth) => {
        if (!mountedRef.current) return;
        setHealth(nextHealth);
      })
      .catch((err) => {
        if (!mountedRef.current || isAbortError(err)) return;
        setHealth({
          lowPowerMode: false,
          databaseRunning: false,
          modelsReady: false,
          modelsLoaded: "Server unreachable",
          memoryFree: "Unknown",
          diskFree: "Unknown",
        });
      })
      .finally(() => {
        healthInFlightRef.current = false;
      });
  }, [api]);

  const loadSuggestions = useCallback(
    (targetMode: SessionMode, targetPreset: ToastmastersPreset) => {
      const seq = ++suggestSeqRef.current;
      setLoadingSuggestions(true);
      void api
        .suggestTopics({
          mode: targetMode,
          preset: targetMode === "toastmasters" ? targetPreset : undefined,
          count: 6,
          signal: abortRef.current?.signal,
        })
        .then((res) => {
          if (!mountedRef.current || suggestSeqRef.current !== seq) return;
          setSuggestions(res.topics);
        })
        .catch((err) => {
          if (!mountedRef.current || suggestSeqRef.current !== seq || isAbortError(err)) return;
          setSuggestions([]);
        })
        .finally(() => {
          if (!mountedRef.current || suggestSeqRef.current !== seq) return;
          setLoadingSuggestions(false);
        });
    },
    [api],
  );

  useEffect(() => {
    mountedRef.current = true;
    const controller = new AbortController();
    abortRef.current = controller;
    loadHealth();
    loadSessions();
    void checkMicPermission().then((perm) => {
      if (mountedRef.current) setMicPermission(perm);
    });
    void listMicDevices().then((devices) => {
      if (!mountedRef.current || devices.length === 0) return;
      setMics(devices);
      setSelectedMic(devices[0].deviceId);
    });
    return () => {
      mountedRef.current = false;
      controller.abort();
      stopPreviewAudio();
      stopMicCheck();
    };
  }, [loadHealth, loadSessions, stopMicCheck, stopPreviewAudio]);

  const effectiveModelsState = models.status?.state ?? health.modelsState;
  const analysisRunning =
    models.status?.busy_reason === "analysis_running" ||
    health.busyReason === "analysis_running" ||
    health.reason === "analyzing_diagram";
  const modelsReady =
    effectiveModelsState !== undefined
      ? effectiveModelsState === "loaded" && !analysisRunning && health.modelsReady !== false
      : health.modelsReady !== false;
  const ready = !health.lowPowerMode && health.databaseRunning && modelsReady;
  const prevModelsStateRef = useRef(models.status?.state);

  useEffect(() => {
    models.setHealthReady(ready);
  }, [models.setHealthReady, ready]);

  useEffect(() => {
    const current = models.status?.state;
    if (prevModelsStateRef.current !== undefined && prevModelsStateRef.current !== current) {
      loadHealth();
    }
    prevModelsStateRef.current = current;
  }, [models.status?.state, loadHealth]);

  useEffect(() => {
    const intervalMs = ready ? HEALTH_POLL_READY_MS : HEALTH_POLL_NOT_READY_MS;
    const timer = window.setInterval(() => {
      loadHealth();
    }, intervalMs);
    return () => {
      window.clearInterval(timer);
    };
  }, [ready, loadHealth]);

  useEffect(() => {
    const onFocus = () => loadHealth();
    const onVisibility = () => {
      if (document.visibilityState === "visible") {
        loadHealth();
      }
    };
    window.addEventListener("focus", onFocus);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("focus", onFocus);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [loadHealth]);

  useEffect(() => {
    loadSuggestions(mode, preset);
  }, [loadSuggestions, mode, preset]);

  useEffect(() => {
    const trimmed = topic.trim();
    if (!trimmed) {
      checkSeqRef.current += 1;
      setCheckingTopic(false);
      setTopicCheck({ ok: true });
      return;
    }
    const seq = ++checkSeqRef.current;
    setCheckingTopic(true);
    const timer = window.setTimeout(() => {
      void api
        .checkTopic({
          mode,
          preset: mode === "toastmasters" ? preset : undefined,
          topic: trimmed,
        })
        .then((result) => {
          if (mountedRef.current && checkSeqRef.current === seq) {
            setTopicCheck(result);
            setCheckingTopic(false);
          }
        })
        .catch(() => {
          if (mountedRef.current && checkSeqRef.current === seq) {
            setTopicCheck({ ok: true });
            setCheckingTopic(false);
          }
        });
    }, 180);
    return () => {
      window.clearTimeout(timer);
    };
  }, [api, mode, preset, topic]);

  async function handleGenerate() {
    const seq = ++genSeqRef.current;
    setGenerating(true);
    setGenError(null);
    try {
      const response = await api.generateTopic({
        mode,
        preset: mode === "toastmasters" ? preset : undefined,
        theme: theme.trim() || undefined,
      });
      if (!mountedRef.current || genSeqRef.current !== seq) return;
      setTopic(response.topic);
      setTopicSource(response.source);
      setFallbackReason(response.source === "list" ? (response.fallbackReason ?? null) : null);
    } catch (error) {
      if (!mountedRef.current || genSeqRef.current !== seq) return;
      setGenError(
        error instanceof Error
          ? error.message
          : "Couldn't write a new topic, try again or type one",
      );
    } finally {
      if (mountedRef.current && genSeqRef.current === seq) {
        setGenerating(false);
      }
    }
  }

  async function handleCheckMic() {
    if (checkingMic) {
      stopMicCheck();
      return;
    }
    stopMicCheck();
    setCheckingMic(true);
    try {
      const stream = await requestMicAccess(
        selectedMic === "default" ? undefined : selectedMic,
      );
      if (!mountedRef.current) {
        stream.getTracks().forEach((track) => track.stop());
        return;
      }
      setMicPermission("granted");
      const devices = await listMicDevices();
      if (mountedRef.current && devices.length > 0) {
        setMics(devices);
      }
      if (typeof AudioContext === "undefined") {
        stream.getTracks().forEach((track) => track.stop());
        setMicLevel(0);
        setMicMessage("Microphone permission granted.");
        setCheckingMic(false);
        return;
      }
      const ctx = new AudioContext();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      const samples = new Float32Array(analyser.fftSize);
      setMicMessage("Listening… speak to test your microphone.");

      let finished = false;
      let sampleTimer: ReturnType<typeof setInterval> | null = null;
      let endTimer: ReturnType<typeof setTimeout> | null = null;
      const finish = (completed: boolean) => {
        if (finished) return;
        finished = true;
        if (sampleTimer !== null) clearInterval(sampleTimer);
        if (endTimer !== null) clearTimeout(endTimer);
        if (stopMicCheckRef.current === stopNow) stopMicCheckRef.current = null;
        source.disconnect();
        stream.getTracks().forEach((track) => track.stop());
        void ctx.close().catch(() => undefined);
        if (mountedRef.current) {
          setMicLevel(0);
          setCheckingMic(false);
          if (completed) setMicMessage("Microphone ready.");
        }
      };
      const stopNow = () => finish(false);
      stopMicCheckRef.current = stopNow;

      sampleTimer = setInterval(() => {
        if (typeof analyser.getFloatTimeDomainData !== "function") return;
        analyser.getFloatTimeDomainData(samples);
        let sum = 0;
        for (let i = 0; i < samples.length; i++) {
          sum += samples[i] * samples[i];
        }
        const rms = Math.min(1, Math.sqrt(sum / samples.length) * 4);
        if (mountedRef.current) setMicLevel(rms);
      }, 60);

      endTimer = setTimeout(() => finish(true), 3000);
    } catch {
      if (mountedRef.current) {
        setMicPermission("denied");
        setMicMessage("Microphone permission denied or unavailable.");
        setMicLevel(0);
        setCheckingMic(false);
      }
    }
  }

  function handleModeSelect(nextMode: SessionMode) {
    genSeqRef.current += 1;
    setGenerating(false);
    setMode(nextMode);
    setTopic("");
    setGenError(null);
    setFallbackReason(null);
    setCheckingTopic(false);
    setTopicCheck({ ok: true });
  }

  function handlePresetSelect(nextPreset: ToastmastersPreset) {
    genSeqRef.current += 1;
    setGenerating(false);
    setPreset(nextPreset);
    setTopic("");
    setGenError(null);
    setFallbackReason(null);
    setCheckingTopic(false);
    setTopicCheck({ ok: true });
  }

  function handlePickSuggestion(picked: string) {
    setTopic(picked);
    setGenError(null);
  }

  function handlePersonaSelect(next: PersonaId) {
    setPersona(next);
    saveStoredPersona(next);
  }

  async function handlePreviewPersona(targetId: PersonaId) {
    if (!api.previewPersona || previewingPersona) return;
    stopPreviewAudio();
    setPreviewingPersona(targetId);
    try {
      const blob = await api.previewPersona(targetId);
      if (!mountedRef.current) return;
      if (typeof URL.createObjectURL === "function" && typeof Audio !== "undefined") {
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        let cleaned = false;
        const cleanup = () => {
          if (cleaned) return;
          cleaned = true;
          audio.onended = null;
          audio.onerror = null;
          URL.revokeObjectURL(url);
          if (stopPreviewRef.current === stopCurrent) {
            stopPreviewRef.current = null;
          }
        };
        const stopCurrent = () => {
          audio.pause();
          cleanup();
        };
        stopPreviewRef.current = stopCurrent;
        audio.onended = cleanup;
        audio.onerror = cleanup;
        await audio.play().catch(cleanup);
      }
    } catch (error) {
      if (!mountedRef.current) return;
      showToast(error instanceof Error ? error.message : "Voice preview unavailable.");
    } finally {
      if (mountedRef.current) setPreviewingPersona(null);
    }
  }

  function handleStart() {
    stopPreviewAudio();
    stopMicCheck();
    const target = mode === "toastmasters" ? "/live/toastmasters" : "/live/system-design";
    navigate(target, {
      state: {
        topic: topic.trim(),
        preset,
        persona,
        headphones,
        timingChimes: mode === "toastmasters" ? timingChimes : false,
        deviceId: selectedMic === "default" ? undefined : selectedMic,
        autoStart: true,
      },
    });
  }

  const modeCount = sessions.filter((session) => session.mode === mode).length;
  const readinessBadge = readinessBadgeFor(ready, health, effectiveModelsState, analysisRunning);
  const canStart =
    Boolean(topic.trim()) &&
    topicCheck.ok &&
    !checkingTopic &&
    health.databaseRunning &&
    modelsReady;
  const startDisabledReason = !health.databaseRunning
    ? "Local server is not reachable"
    : analysisRunning
      ? "Image analysis is running. Models will reload automatically."
      : effectiveModelsState === "unloaded"
        ? "Models are unloaded. Load models to start a session."
        : effectiveModelsState === "loading"
          ? "Models are loading."
          : effectiveModelsState === "unloading"
            ? "Models are unloading."
            : !modelsReady
              ? "Models are not ready yet."
              : undefined;
  const topicLabel =
    mode === "toastmasters" && preset === "tm_topics"
      ? "Table Topics prompt"
      : mode === "toastmasters"
        ? "Speech title"
        : "Topic";
  const randomiseLabel =
    topicSource === "list" ? "Pick a random topic" : "Generate with the local model";
  const fallbackNote =
    fallbackReason === "live_session"
      ? "Using the built-in list while a session is live"
      : fallbackReason === "warming_up"
        ? "Using the built-in list while models warm up"
        : null;

  const trimmedQuery = searchQuery.trim().toLowerCase();
  const searchState = useSessionSearch(
    api,
    searchQuery,
    filterMode === "all" ? undefined : filterMode,
  );
  const filteredSessions = sessions.filter((session) => {
    const modeMatches = filterMode === "all" || session.mode === filterMode;
    const textMatches =
      !trimmedQuery ||
      `${session.title} ${session.snip}`.toLowerCase().includes(trimmedQuery);
    return modeMatches && textMatches;
  });
  const searchHitSessionIds = new Set(searchState.hits.map((hit) => hit.session_id));
  const titleOnlySessions =
    trimmedQuery.length >= 2
      ? filteredSessions.filter((session) => !searchHitSessionIds.has(session.id))
      : filteredSessions;

  const checks: Array<[boolean, string, string]> = [
    [
      !health.lowPowerMode,
      "Power",
      health.lowPowerMode ? "Low Power Mode on" : "AC power, Low Power Mode off",
    ],
    [
      health.databaseRunning,
      "Local server",
      health.databaseRunning ? "Running" : "Not reachable",
    ],
    [modelsReady, "Speech models", health.modelsLoaded],
    [true, "Memory", health.memoryFree],
    [true, "Disk", health.diskFree],
  ];

  const meterBars = Array.from({ length: 14 }, (_, idx) => {
    const weight = 1 - Math.abs(idx - 7) / 10;
    const heightPct = micLevel > 0 ? Math.max(20, Math.round(18 + micLevel * 75 * weight)) : 20;
    return { heightPct, on: heightPct > 40 };
  });

  return (
    <main className="wrap stack" style={{ gap: 22 }}>
      <div>
        <h1>Start a session</h1>
        <p className="dim" style={{ marginTop: 6 }}>
          Everything runs on this computer. Nothing is sent anywhere.
        </p>
      </div>

      <div>
        {health.lowPowerMode && (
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
        {!health.databaseRunning && (
          <div className="banner bad" role="alert">
            <div className="grow">
              <b>The local server is not reachable.</b> Sessions cannot be saved or started until
              it is running. Start the server, then press Retry.
            </div>
            <button
              className="btn"
              type="button"
              onClick={() => {
                loadHealth();
                loadSessions();
                showToast("Retrying…");
              }}
            >
              Retry
            </button>
          </div>
        )}
        {health.databaseRunning &&
          (analysisRunning || (effectiveModelsState && effectiveModelsState !== "loaded")) && (
          <div className="banner warn" role="status" data-testid="models-banner">
            <div className="grow">
              {analysisRunning ? (
                <>
                  <b>Image analysis running.</b> Speech models will reload automatically when it
                  finishes.
                </>
              ) : effectiveModelsState === "loading" ? (
                <>
                  <b>Loading models…</b> ({models.loadingElapsedS} s elapsed). Cold load takes about
                  a minute.
                </>
              ) : effectiveModelsState === "unloading" ? (
                <>
                  <b>Unloading models…</b> Releasing GPU memory.
                </>
              ) : (
                <>
                  <b>Models are unloaded.</b> Load them before starting a session (~22 GB, about a
                  minute).
                  {models.status?.last_error ? ` Last error: ${models.status.last_error}` : ""}
                </>
              )}
              {models.actionError && (
                <div style={{ marginTop: 4 }} role="alert">
                  {models.actionError.message}
                </div>
              )}
            </div>
            {effectiveModelsState === "unloaded" && !analysisRunning && (
              <div className="row" style={{ gap: 8 }}>
                <button
                  className="btn primary"
                  type="button"
                  disabled={models.busy}
                  onClick={() => void models.loadModels()}
                >
                  {models.status?.last_error ? "Retry load" : "Load models"}
                </button>
                {models.actionError?.code === "insufficient_memory" && (
                  <button
                    className="btn"
                    type="button"
                    disabled={models.busy}
                    onClick={() => void models.loadModels({ force: true })}
                  >
                    Load anyway
                  </button>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      <section className="stack" aria-labelledby="mode-h">
        <h2 id="mode-h">What do you want to practise?</h2>
        <div className="modes">
          <button
            type="button"
            className="mode"
            aria-pressed={mode === "system_design"}
            onClick={() => handleModeSelect("system_design")}
          >
            <span className="eyebrow">Conversation</span>
            <h3>System design interview</h3>
            <ul>
              <li>The agent asks, you answer out loud</li>
              <li>Interrupt it any time</li>
              <li>Scored on six points afterwards</li>
            </ul>
          </button>
          <button
            type="button"
            className="mode"
            aria-pressed={mode === "toastmasters"}
            onClick={() => handleModeSelect("toastmasters")}
          >
            <span className="eyebrow">Speech</span>
            <h3>Toastmasters speech</h3>
            <ul>
              <li>The agent stays silent and keeps time</li>
              <li>Pace and filler words measured</li>
              <li>Spoken evaluation when you finish</li>
            </ul>
          </button>
        </div>

        <div className="card flat stack">
          {mode === "toastmasters" && (
            <div className="stack" style={{ gap: 8 }}>
              <div
                className="seg"
                role="group"
                aria-label="Speech length"
                style={{ alignSelf: "flex-start" }}
              >
                <button
                  type="button"
                  aria-pressed={preset === "tm_standard"}
                  onClick={() => handlePresetSelect("tm_standard")}
                >
                  Standard 5 to 7 min
                </button>
                <button
                  type="button"
                  aria-pressed={preset === "tm_topics"}
                  onClick={() => handlePresetSelect("tm_topics")}
                >
                  Table Topics 1 to 2 min
                </button>
              </div>
              <div className="stack" style={{ gap: 4 }}>
                <label className="switch">
                  <input
                    type="checkbox"
                    checked={timingChimes}
                    onChange={(event) => setTimingChimes(event.target.checked)}
                  />
                  Timing chimes (yellow, red, overtime)
                </label>
                <span className="faint" style={{ fontSize: "0.8125rem" }}>
                  {CHIME_WARNING_TEXT}
                </span>
              </div>
            </div>
          )}

          <div className="stack" style={{ gap: 8 }}>
            <span className="dim" id="persona-style-label" style={{ fontSize: "0.8125rem" }}>
              {mode === "toastmasters" ? "Evaluator style" : "Interviewer style"}
            </span>
            <div
              className="persona-grid"
              role="group"
              aria-label="Interviewer style"
              aria-labelledby="persona-style-label"
            >
              {PERSONAS.map((item) => {
                const selected = persona === item.id;
                const isPreviewing = previewingPersona === item.id;
                return (
                  <div
                    key={item.id}
                    className={`persona-card${selected ? " selected" : ""}`}
                    data-persona={item.id}
                  >
                    <button
                      type="button"
                      className="persona-select-btn"
                      aria-label={`${item.label}: ${item.description}`}
                      aria-pressed={selected}
                      onClick={() => handlePersonaSelect(item.id)}
                    >
                      <PersonaAvatar
                        persona={item.id}
                        size={112}
                        decorative
                        className="persona-card-avatar"
                      />
                      <span className="persona-label">{item.label}</span>
                      <span className="persona-desc">{item.description}</span>
                    </button>
                    {api.previewPersona && (
                      <button
                        type="button"
                        className="btn persona-preview-btn"
                        disabled={previewingPersona !== null}
                        aria-label={`Preview ${item.label} voice`}
                        onClick={() => void handlePreviewPersona(item.id)}
                      >
                        {isPreviewing ? "Previewing…" : "Preview voice"}
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

          <label className="stack" style={{ gap: 6 }}>
            <span className="dim" style={{ fontSize: "0.8125rem" }}>
              {topicLabel}
            </span>
            <input
              type="text"
              autoComplete="off"
              placeholder="Type your own, or generate one"
              value={topic}
              onChange={(event) => {
                setTopic(event.target.value);
                setGenError(null);
              }}
            />
          </label>

          <div className="topic-suggestions stack" style={{ gap: 8 }}>
            <div className="row" style={{ gap: 10 }}>
              <span className="dim" id="pick-one-label" style={{ fontSize: "0.8125rem" }}>
                Pick one
              </span>
              <button
                className="btn topic-shuffle-btn"
                type="button"
                disabled={loadingSuggestions}
                onClick={() => loadSuggestions(mode, preset)}
              >
                {loadingSuggestions ? "Shuffling…" : "Shuffle"}
              </button>
            </div>
            {suggestions.length > 0 ? (
              <div className="topic-chips" role="group" aria-labelledby="pick-one-label">
                {suggestions.map((item) => (
                  <button
                    key={item}
                    type="button"
                    className="topic-chip"
                    aria-pressed={topic.trim() === item}
                    onClick={() => handlePickSuggestion(item)}
                  >
                    {item}
                  </button>
                ))}
              </div>
            ) : !loadingSuggestions ? (
              <div className="faint" style={{ fontSize: "0.8125rem" }}>
                No unused suggestions left in the built-in list. Type your own or generate one.
              </div>
            ) : null}
          </div>

          <div className="row">
            <input
              type="text"
              className="grow"
              autoComplete="off"
              aria-label="Theme for the generated topic (optional)"
              placeholder="Optional theme (e.g. caching)"
              style={{ minWidth: 220 }}
              value={theme}
              onChange={(event) => setTheme(event.target.value)}
            />
            <button
              className="btn topic-generate-btn"
              type="button"
              disabled={generating}
              onClick={() => void handleGenerate()}
            >
              {generating && <span className="btn-spinner" aria-hidden="true" />}
              {generating ? "Writing a topic…" : randomiseLabel}
            </button>
            <button
              className="btn primary big"
              type="button"
              disabled={!canStart}
              title={startDisabledReason}
              onClick={handleStart}
            >
              Start session
            </button>
          </div>

          {fallbackNote && (
            <div className="faint" style={{ fontSize: "0.8125rem" }} role="status">
              {fallbackNote}
            </div>
          )}

          {!topicCheck.ok ? (
            <div className="banner warn" role="alert" style={{ marginBottom: 0 }}>
              <div className="grow">
                You already did this on {topicCheck.when}. Pick a different one.
              </div>
            </div>
          ) : genError ? (
            <div className="banner warn" role="alert" style={{ marginBottom: 0 }}>
              <div className="grow">{genError}</div>
            </div>
          ) : (
            <div className="faint" style={{ fontSize: "0.8125rem" }} aria-live="polite">
              Topics you have already done are never repeated, whether you type them or the model
              writes them. {modeCount} done so far in this mode.
            </div>
          )}
        </div>
      </section>

      <div className="cols">
        <section className="card stack" aria-labelledby="chk-h">
          <div className="row">
            <h2 id="chk-h">Before you start</h2>
            <span className={readinessBadge.cls} data-testid="readiness-badge">
              {readinessBadge.label}
            </span>
          </div>
          <ul className="checks">
            {checks.map(([ok, label, value]) => (
              <li key={label} className={ok ? "" : "bad"}>
                <span className="ic" aria-hidden="true">
                  {ok ? "✓" : "!"}
                </span>
                <span>{label}</span>
                <span className="val">{value}</span>
              </li>
            ))}
          </ul>
          {models.status && (
            <label className="idle-setting-row">
              <span>Unload after idle</span>
              <select
                aria-label="Unload after idle"
                value={models.status.idle_unload_s}
                disabled={models.busy}
                onChange={(event) => void models.updateIdleUnload(Number(event.target.value))}
              >
                {IDLE_UNLOAD_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>
                    {opt.label}
                  </option>
                ))}
              </select>
            </label>
          )}
        </section>

        <section className="card stack">
          <div className="row">
            <h3>Microphone</h3>
            <span
              className={
                micPermission === "granted"
                  ? "pill ok plain"
                  : micPermission === "denied"
                    ? "pill bad plain"
                    : "pill plain"
              }
              style={{ marginLeft: "auto" }}
            >
              {micPermission === "granted"
                ? "Allowed"
                : micPermission === "denied"
                  ? "Blocked"
                  : "Not checked"}
            </span>
          </div>
          <select
            aria-label="Microphone"
            value={selectedMic}
            onChange={(event) => setSelectedMic(event.target.value)}
          >
            {mics.map((device) => (
              <option key={device.deviceId} value={device.deviceId}>
                {device.label}
              </option>
            ))}
          </select>
          <div className="stack" style={{ gap: 8 }}>
            <div className="row">
              <div className="meter grow" aria-hidden="true">
                {meterBars.map((bar, index) => (
                  <i
                    key={index}
                    className={bar.on ? "on" : ""}
                    style={{ height: `${bar.heightPct}%` }}
                  />
                ))}
              </div>
              <button className="btn" type="button" onClick={() => void handleCheckMic()}>
                {checkingMic ? "Stop check" : "Check mic"}
              </button>
            </div>
            <span className="dim" style={{ fontSize: "0.8125rem" }}>
              {micMessage}
            </span>
          </div>
          <label className="switch">
            <input
              type="checkbox"
              checked={headphones}
              onChange={(event) => setHeadphones(event.target.checked)}
            />
            I&apos;m wearing headphones
          </label>
        </section>
      </div>

      <section className="card stack" aria-labelledby="past-h">
        <div className="row" style={{ gap: 10, flexWrap: "wrap" }}>
          <h2 id="past-h">Past sessions</h2>
          <span className="faint grow" style={{ fontSize: "0.8125rem" }}>
            Search covers every word you and the agent said.
          </span>
          <ImportSessionButton onImported={() => loadSessions()} />
        </div>
        <div className="filters">
          <input
            type="search"
            className="grow"
            placeholder="Search past sessions"
            aria-label="Search sessions"
            style={{ minWidth: 220 }}
            value={searchQuery}
            onChange={(event) => setSearchQuery(event.target.value)}
          />
          <div className="seg" role="group" aria-label="Filter by mode">
            <button
              type="button"
              aria-pressed={filterMode === "all"}
              onClick={() => setFilterMode("all")}
            >
              All
            </button>
            <button
              type="button"
              aria-pressed={filterMode === "system_design"}
              onClick={() => setFilterMode("system_design")}
            >
              System design
            </button>
            <button
              type="button"
              aria-pressed={filterMode === "toastmasters"}
              onClick={() => setFilterMode("toastmasters")}
            >
              Toastmasters
            </button>
          </div>
        </div>
        <div>
          {sessionsError ? (
            <div className="banner bad" role="alert" style={{ marginBottom: 0 }}>
              <div className="grow">{sessionsError}</div>
              <button className="btn" type="button" onClick={loadSessions}>
                Retry
              </button>
            </div>
          ) : sessions.length === 0 ? (
            <p className="dim" style={{ padding: "12px 0" }}>
              No sessions yet. Finish one and it shows up here.
            </p>
          ) : searchState.hits.length === 0 && titleOnlySessions.length === 0 ? (
            <p className="dim" style={{ padding: "12px 0" }}>
              {searchState.searching ? "Searching…" : "Nothing matches. Try fewer words."}
            </p>
          ) : (
            <>
              {trimmedQuery.length >= 2 &&
                searchState.hits.map((hit, idx) => {
                  const label = hit.mode === "toastmasters" ? "Toastmasters" : "System design";
                  const speakerLabel =
                    hit.kind === "utterance"
                      ? `${hit.speaker === "user" ? "You" : "Agent"} · Turn ${hit.turn}`
                      : hit.kind.replace("_", " ");
                  return (
                    <div
                      className="hit"
                      key={`hit-${hit.session_id}-${hit.kind}-${hit.turn}-${idx}`}
                      data-testid="search-hit"
                    >
                      <div className="row" style={{ gap: 10 }}>
                        <span className="title">{hit.title}</span>
                        <span className="tag">{label}</span>
                        <span className="faint mono" style={{ fontSize: "0.75rem" }}>
                          {speakerLabel}
                        </span>
                      </div>
                      <div className="snip">
                        <SnippetHighlight snippet={hit.snippet} matches={hit.matches} />
                      </div>
                      <div className="acts">
                        <Link className="btn" to={searchHitHref(hit)}>
                          Open match →
                        </Link>
                      </div>
                    </div>
                  );
                })}
              {titleOnlySessions.map((session) => {
              const label = session.mode === "toastmasters" ? "Toastmasters" : "System design";
              const reviewPath =
                session.mode === "toastmasters"
                  ? `/review/toastmasters/${session.id}`
                  : `/review/system-design/${session.id}`;
              return (
                <div className="hit" key={session.id}>
                  <div className="row" style={{ gap: 10 }}>
                    <span className="title">{session.title}</span>
                    <span className="tag">{label}</span>
                    <span className={`pill ${session.pill[0]} plain`}>{session.pill[1]}</span>
                  </div>
                  <div className="snip">
                    {session.snip ? (
                      <HighlightText text={session.snip} query={searchQuery} />
                    ) : (
                      session.stat
                    )}
                  </div>
                  <div
                    className="faint mono"
                    style={{ fontSize: "0.75rem", gridColumn: 1 }}
                  >
                    {session.when} · {session.dur}
                  </div>
                  <div className="acts">
                    {session.resumable && <ResumeSessionLink session={session} />}
                    <Link className="btn" to={reviewPath}>
                      Review
                    </Link>
                  </div>
                </div>
              );
            })}
            </>
          )}
        </div>
      </section>

      <p className="faint" style={{ fontSize: "0.8125rem" }}>
        Buddy is a personal experiment in building voice agents that run fully on this Mac: speech
        in, speech out, local models, no cloud.
      </p>

      {toast && (
        <div className="toast" role="status">
          {toast}
        </div>
      )}
    </main>
  );
}

import type { PersonaId } from "../api/personas";

import type { DeliveryMetrics } from "../api/types";

export type SessionMode = "system_design" | "toastmasters";

export type SessionAction = "new" | "resume";

export type SessionStateName =
  | "idle"
  | "active_listening"
  | "active_thinking"
  | "evaluating"
  | "active_speaking"
  | "paused"
  | "disconnected_grace"
  | "ending"
  | "ended";

export type Speaker = "user" | "agent";

export type UtteranceStatus = "final" | "interrupted";

export type TimerSignalKind =
  | "wrap_up"
  | "time_up"
  | "green"
  | "yellow"
  | "red"
  | "overtime";

export type TtsStopReason = "barge_in" | "pause" | "cancel";

export const WS_CLOSE_SUPERSEDED = 4001;
export const WS_CLOSE_PROTOCOL_ERROR = 4002;
export const WS_CLOSE_WARMING_UP = 4003;
export const WS_CLOSE_SESSION_NOT_FOUND = 4004;
export const WS_CLOSE_TOPIC_REPEAT = 4008;
export const WS_CLOSE_SESSION_BUSY = 4009;
export const HEARTBEAT_INTERVAL_MS = 5000;
export const DEAD_LINK_TIMEOUT_MS = 15000;
export const GRACE_DURATION_MS = 10000;
export const OUTBOUND_RING_CAPACITY = 1500;
export const RECONNECT_BASE_MS = 250;
export const RECONNECT_MAX_MS = 10000;
export const PLAYBACK_JITTER_MS = 40;
export const CAPTURE_SAMPLE_RATE = 16000;
export const CAPTURE_FRAME_MS = 20;
export const CAPTURE_FRAME_SAMPLES = 320;
export const PLAYBACK_SAMPLE_RATE = 24000;

export interface ProtocolWarning {
  code: string;
  message: string;
  recoverable: boolean;
}

export interface SessionHelloMessage {
  type: "session.hello";
  mode: SessionAction;
  session_mode: SessionMode;
  session_id?: string;
  headphones: boolean;
  topic?: string;
  persona?: PersonaId;
  mode_config?: Record<string, unknown>;
  client_id: string;
  last_acked_server_seq: number;
}

export interface SessionPauseMessage {
  type: "session.pause";
  ctrl_seq: number;
  last_audio_seq?: number;
}

export interface SessionResumeMessage {
  type: "session.resume";
  ctrl_seq: number;
}

export interface SessionEndMessage {
  type: "session.end";
  ctrl_seq: number;
  last_audio_seq?: number;
}

export interface ToastmastersFinishSpeechMessage {
  type: "toastmasters.finish_speech";
  ctrl_seq: number;
  last_audio_seq: number;
}

export interface TtsPlaybackAckMessage {
  type: "tts.playback_ack";
  ctrl_seq?: number;
  turn_id: number;
  played_ms: number;
  last_chunk_idx: number | null;
  end_of_turn?: boolean;
}

export interface AckMessage {
  type: "ack";
  acked_seq: number;
}

export interface PingMessage {
  type: "ping";
  wall_ts_ms: number;
}

export interface PongMessage {
  type: "pong";
  wall_ts_ms: number;
}

export interface ClientDeviceChangedMessage {
  type: "client.device_changed";
  ctrl_seq: number;
  device_label: string;
  sample_rate: number;
}

export interface ClientAudioGapMessage {
  type: "client.audio_gap";
  ctrl_seq: number;
  from_seq: number;
  to_seq: number;
}

export type ClientMessage =
  | SessionHelloMessage
  | SessionPauseMessage
  | SessionResumeMessage
  | SessionEndMessage
  | ToastmastersFinishSpeechMessage
  | TtsPlaybackAckMessage
  | AckMessage
  | PingMessage
  | PongMessage
  | ClientDeviceChangedMessage
  | ClientAudioGapMessage;

export interface SessionWelcomeMessage {
  type: "session.welcome";
  session_id: string;
  mode: SessionMode;
  persona?: string;
  state: SessionStateName;
  server_seq: number;
  last_acked_client_seq: number;
  session_ms: number;
  warnings: ProtocolWarning[];
  restoring?: boolean;
}

export interface SessionStateMessage {
  type: "session.state";
  seq?: number;
  state: SessionStateName;
  session_ms: number;
  turn_id: number;
  mode: SessionMode;
  speech_ended?: boolean;
  speech_eval_delivered?: boolean;
}

export interface TranscriptPartialMessage {
  type: "transcript.partial";
  turn_id: number;
  speaker: Speaker;
  text: string;
  clause_ms?: number;
}

export interface TranscriptFinalMessage {
  type: "transcript.final";
  seq?: number;
  turn_id?: number;
  utterance_id?: string | number;
  speaker: Speaker;
  status: UtteranceStatus;
  text: string;
  played_ms?: number;
  session_start_ms?: number;
  citations?: unknown[];
}

export interface TimerSignalMessage {
  type: "timer.signal";
  seq?: number;
  signal: TimerSignalKind;
  elapsed_ms: number;
}

export interface TtsStopMessage {
  type: "tts.stop";
  seq?: number;
  turn_id: number;
  reason: TtsStopReason;
}

export interface SummaryMessage {
  type: "summary.rolling" | "summary.final";
  seq?: number;
  text: string;
  metrics?: Record<string, unknown>;
}

export interface ErrorMessage {
  type: "error";
  code: string;
  message: string;
  recoverable: boolean;
}

export interface WarningMessage {
  type: "warning";
  code: string;
  message: string;
  recoverable: boolean;
}

export interface InfoMessage {
  type: "info";
  code: string;
  message: string;
}

export type RestoringStatus = "restoring" | "ready" | "failed";

export interface RestoringMessage {
  type: "session.restoring";
  status: RestoringStatus;
  turns: number;
  history_tokens: number;
  speech_ended: boolean;
  speech_eval_delivered: boolean;
}

export interface SpeechMetricsMessage {
  type: "speech.metrics";
  metrics: DeliveryMetrics;
}

export type ServerMessage =
  | SessionWelcomeMessage
  | SessionStateMessage
  | TranscriptPartialMessage
  | TranscriptFinalMessage
  | TimerSignalMessage
  | TtsStopMessage
  | SummaryMessage
  | ErrorMessage
  | WarningMessage
  | InfoMessage
  | RestoringMessage
  | SpeechMetricsMessage
  | AckMessage
  | PingMessage
  | PongMessage;

const VALID_MODES = new Set<string>(["system_design", "toastmasters"]);
const VALID_STATES = new Set<string>([
  "idle",
  "active_listening",
  "active_thinking",
  "evaluating",
  "active_speaking",
  "paused",
  "disconnected_grace",
  "ending",
  "ended",
]);
const VALID_SIGNALS = new Set<string>([
  "wrap_up",
  "time_up",
  "green",
  "yellow",
  "red",
  "overtime",
]);
const VALID_STOP_REASONS = new Set<string>(["barge_in", "pause", "cancel"]);

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function asNumber(value: unknown, fallback = 0): number {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function asOptionalNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function asString(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value : fallback;
}

function parseMode(value: unknown): SessionMode {
  return typeof value === "string" && VALID_MODES.has(value)
    ? (value as SessionMode)
    : "system_design";
}

function parseState(value: unknown): SessionStateName | null {
  if (typeof value !== "string" || !VALID_STATES.has(value)) return null;
  return value as SessionStateName;
}

function parseSpeaker(value: unknown): Speaker | null {
  if (value === "user" || value === "agent") return value;
  return null;
}

function parseWarningItem(item: unknown): ProtocolWarning | null {
  if (typeof item === "string") {
    return { code: "warning", message: item, recoverable: true };
  }
  if (!isRecord(item)) return null;
  const message = asString(item.message);
  const code = asString(item.code, "warning");
  if (!message && !code) return null;
  return {
    code,
    message: message || code,
    recoverable: typeof item.recoverable === "boolean" ? item.recoverable : true,
  };
}

function parseWarnings(value: unknown): ProtocolWarning[] {
  if (!Array.isArray(value)) return [];
  const out: ProtocolWarning[] = [];
  for (const item of value) {
    const parsed = parseWarningItem(item);
    if (parsed) out.push(parsed);
  }
  return out;
}

function parseWelcome(raw: Record<string, unknown>): SessionWelcomeMessage | null {
  const state = parseState(raw.state) ?? "active_listening";
  const mode = parseMode(raw.session_mode ?? raw.mode);
  const welcome: SessionWelcomeMessage = {
    type: "session.welcome",
    session_id: asString(raw.session_id, "local-session"),
    mode,
    state,
    server_seq: asNumber(raw.server_seq, 0),
    last_acked_client_seq: asNumber(raw.last_acked_client_seq, 0),
    session_ms: asNumber(raw.session_ms, 0),
    warnings: parseWarnings(raw.warnings),
  };
  if (typeof raw.persona === "string" && raw.persona.trim()) {
    welcome.persona = raw.persona.trim();
  }
  if (typeof raw.restoring === "boolean") welcome.restoring = raw.restoring;
  return welcome;
}

function parseSessionState(raw: Record<string, unknown>): SessionStateMessage | null {
  const state = parseState(raw.state);
  if (!state) return null;
  const msg: SessionStateMessage = {
    type: "session.state",
    state,
    session_ms: asNumber(raw.session_ms, 0),
    turn_id: asNumber(raw.turn_id, 0),
    mode: parseMode(raw.mode),
  };
  const seq = asOptionalNumber(raw.seq);
  if (seq !== undefined) msg.seq = seq;
  if (typeof raw.speech_ended === "boolean") msg.speech_ended = raw.speech_ended;
  if (typeof raw.speech_eval_delivered === "boolean") {
    msg.speech_eval_delivered = raw.speech_eval_delivered;
  }
  return msg;
}

function parseTranscriptPartial(raw: Record<string, unknown>): TranscriptPartialMessage | null {
  const speaker = parseSpeaker(raw.speaker);
  if (!speaker || typeof raw.text !== "string") return null;
  const msg: TranscriptPartialMessage = {
    type: "transcript.partial",
    turn_id: asNumber(raw.turn_id, 0),
    speaker,
    text: raw.text,
  };
  const clauseMs = asOptionalNumber(raw.clause_ms);
  if (clauseMs !== undefined && clauseMs > 0) {
    msg.clause_ms = clauseMs;
  }
  return msg;
}

function parseTranscriptFinal(raw: Record<string, unknown>): TranscriptFinalMessage | null {
  const speaker = parseSpeaker(raw.speaker);
  if (!speaker || typeof raw.text !== "string") return null;
  const status: UtteranceStatus = raw.status === "interrupted" ? "interrupted" : "final";
  const msg: TranscriptFinalMessage = {
    type: "transcript.final",
    speaker,
    status,
    text: raw.text,
  };
  const seq = asOptionalNumber(raw.seq);
  if (seq !== undefined) msg.seq = seq;
  const turnId = asOptionalNumber(raw.turn_id);
  if (turnId !== undefined) msg.turn_id = turnId;
  if (typeof raw.utterance_id === "string" || typeof raw.utterance_id === "number") {
    msg.utterance_id = raw.utterance_id;
  }
  const playedMs = asOptionalNumber(raw.played_ms);
  if (playedMs !== undefined) msg.played_ms = playedMs;
  const startMs = asOptionalNumber(raw.session_start_ms);
  if (startMs !== undefined) msg.session_start_ms = startMs;
  if (Array.isArray(raw.citations)) msg.citations = raw.citations;
  return msg;
}

function parseTimerSignal(raw: Record<string, unknown>): TimerSignalMessage | null {
  if (typeof raw.signal !== "string" || !VALID_SIGNALS.has(raw.signal)) return null;
  const msg: TimerSignalMessage = {
    type: "timer.signal",
    signal: raw.signal as TimerSignalKind,
    elapsed_ms: asNumber(raw.elapsed_ms, 0),
  };
  const seq = asOptionalNumber(raw.seq);
  if (seq !== undefined) msg.seq = seq;
  return msg;
}

function parseTtsStop(raw: Record<string, unknown>): TtsStopMessage | null {
  const turnId = asOptionalNumber(raw.turn_id);
  if (turnId === undefined) return null;
  const reason: TtsStopReason =
    typeof raw.reason === "string" && VALID_STOP_REASONS.has(raw.reason)
      ? (raw.reason as TtsStopReason)
      : "cancel";
  const msg: TtsStopMessage = {
    type: "tts.stop",
    turn_id: turnId,
    reason,
  };
  const seq = asOptionalNumber(raw.seq);
  if (seq !== undefined) msg.seq = seq;
  return msg;
}

function parseSummary(
  type: "summary.rolling" | "summary.final",
  raw: Record<string, unknown>,
): SummaryMessage | null {
  if (typeof raw.text !== "string") return null;
  const msg: SummaryMessage = { type, text: raw.text };
  const seq = asOptionalNumber(raw.seq);
  if (seq !== undefined) msg.seq = seq;
  if (isRecord(raw.metrics)) msg.metrics = raw.metrics;
  return msg;
}

function parseSpeechMetrics(raw: Record<string, unknown>): SpeechMetricsMessage | null {
  if (!isRecord(raw.metrics)) return null;
  const m = raw.metrics;
  const win = isRecord(m.target_window) ? m.target_window : {};
  const within =
    m.within_window === "under" || m.within_window === "within" || m.within_window === "over"
      ? m.within_window
      : "under";
  const fillerCounts: Record<string, number> = {};
  if (isRecord(m.filler_counts)) {
    for (const [k, v] of Object.entries(m.filler_counts)) {
      if (typeof v === "number" && Number.isFinite(v)) fillerCounts[k] = v;
    }
  }
  const pausePositions = Array.isArray(m.pause_positions_ms)
    ? m.pause_positions_ms.filter((v): v is number => typeof v === "number" && Number.isFinite(v))
    : [];
  return {
    type: "speech.metrics",
    metrics: {
      duration_s: asNumber(m.duration_s, 0),
      target_window: {
        min_s: asNumber(win.min_s, 300),
        max_s: asNumber(win.max_s, 420),
      },
      within_window: within,
      total_words: asNumber(m.total_words, 0),
      words_per_minute: asNumber(m.words_per_minute, 0),
      filler_counts: fillerCounts,
      filler_total: asNumber(m.filler_total, 0),
      filler_per_minute: asNumber(m.filler_per_minute, 0),
      long_pauses: typeof m.long_pauses === "number" ? m.long_pauses : null,
      pauses_measured: Boolean(m.pauses_measured),
      pause_positions_ms: pausePositions,
      lead_in_s: typeof m.lead_in_s === "number" && Number.isFinite(m.lead_in_s) ? m.lead_in_s : null,
      trailing_s:
        typeof m.trailing_s === "number" && Number.isFinite(m.trailing_s) ? m.trailing_s : null,
    },
  };
}

export function isLowPowerWarning(warning: Pick<ProtocolWarning, "code" | "message">): boolean {
  const haystack = `${warning.code} ${warning.message}`.toLowerCase();
  return haystack.includes("low_power") || haystack.includes("low power");
}

const ERROR_CODE_MESSAGES: Record<string, string> = {
  llm_timeout: "The model took too long to reply. Try again.",
  llm_error: "The model couldn't finish a reply. Try again.",
  tts_timeout: "Voice synthesis timed out. Try again.",
  tts_error: "Voice synthesis failed. Try again.",
  stt_error: "Couldn't transcribe your speech. Try speaking again.",
  stt_timeout: "Speech transcription timed out. Try speaking again.",
  resume_failed: "Could not restore the conversation. You can keep talking.",
  kv_rebuild_failed: "Could not rebuild the conversation memory. You can keep talking.",
  server_warming_up: "Server is still warming up models. Try again in a moment.",
  models_unloaded:
    "Models are unloaded. Click Load in the top bar to load them before starting a session.",
  models_loading: "Models are loading. Wait for them to finish, then try again.",
  models_unloading: "Models are unloading. Try again in a moment.",
  insufficient_memory:
    "Not enough free memory to load the models right now. Close other apps or force load anyway.",
  session_busy:
    "Another session is already active on the server. Close the other tab or end that session, then reconnect.",
  session_not_found:
    "That session is no longer active on the server. Start a new session instead.",
  topic_repeat: "You already practised this topic. Pick a different one.",
  protocol_error: "Connection failed due to a protocol error. Please reconnect.",
  bad_hello: "Connection failed due to a protocol error. Please reconnect.",
  unknown_error: "Something went wrong. Please try again.",
};

export function formatSessionError(
  error: Pick<ErrorMessage, "code" | "message" | "recoverable">,
): string {
  const code = error.code.trim().toLowerCase();
  const raw = error.message.trim();
  if (
    code === "session_not_found" &&
    raw &&
    !raw.toLowerCase().includes("session_not_found") &&
    !raw.toLowerCase().includes("watchdog")
  ) {
    return raw;
  }
  if (code in ERROR_CODE_MESSAGES) {
    return ERROR_CODE_MESSAGES[code];
  }
  if (code.startsWith("stt_")) {
    return ERROR_CODE_MESSAGES.stt_error;
  }
  if (
    !raw ||
    raw.toLowerCase().includes("watchdog") ||
    raw.toLowerCase().startsWith(`${code}:`)
  ) {
    return error.recoverable
      ? "Something went wrong. Please try again."
      : "The session hit an error and stopped.";
  }
  return raw;
}

export function parseServerMessage(rawText: string): ServerMessage | null {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch {
    return null;
  }
  if (!isRecord(parsed) || typeof parsed.type !== "string") return null;

  switch (parsed.type) {
    case "session.welcome":
      return parseWelcome(parsed);
    case "session.state":
      return parseSessionState(parsed);
    case "transcript.partial":
      return parseTranscriptPartial(parsed);
    case "transcript.final":
      return parseTranscriptFinal(parsed);
    case "timer.signal":
      return parseTimerSignal(parsed);
    case "tts.stop":
      return parseTtsStop(parsed);
    case "summary.rolling":
    case "summary.final":
      return parseSummary(parsed.type, parsed);
    case "error":
      return {
        type: "error",
        code: asString(parsed.code, "unknown_error"),
        message: asString(parsed.message, "Unknown server error"),
        recoverable: typeof parsed.recoverable === "boolean" ? parsed.recoverable : true,
      };
    case "warning":
      return {
        type: "warning",
        code: asString(parsed.code, "warning"),
        message: asString(parsed.message, "Warning"),
        recoverable: typeof parsed.recoverable === "boolean" ? parsed.recoverable : true,
      };
    case "info":
      return {
        type: "info",
        code: asString(parsed.code, "info"),
        message: asString(parsed.message, ""),
      };
    case "session.restoring": {
      const status = parsed.status;
      if (status !== "restoring" && status !== "ready" && status !== "failed") return null;
      return {
        type: "session.restoring",
        status,
        turns: asNumber(parsed.turns, 0),
        history_tokens: asNumber(parsed.history_tokens, 0),
        speech_ended: parsed.speech_ended === true,
        speech_eval_delivered: parsed.speech_eval_delivered === true,
      };
    }
    case "speech.metrics":
      return parseSpeechMetrics(parsed);
    case "ack": {
      const ackedSeq = asOptionalNumber(parsed.acked_seq);
      if (ackedSeq === undefined) return null;
      return { type: "ack", acked_seq: ackedSeq };
    }
    case "ping":
      return { type: "ping", wall_ts_ms: asNumber(parsed.wall_ts_ms, Date.now()) };
    case "pong":
      return { type: "pong", wall_ts_ms: asNumber(parsed.wall_ts_ms, Date.now()) };
    default:
      return null;
  }
}

export function serializeClientMessage(message: ClientMessage): string {
  return JSON.stringify(message);
}

import { DEFAULT_PERSONA_ID, type PersonaId } from "../api/personas";
import type { DeliveryMetrics } from "../api/types";
import { AudioPlaybackController, type PlaybackOutput } from "../audio/playback";
import {
  MSG_AUDIO_DOWN,
  decodeAudioFrame,
  encodeAudioUp,
  type DecodedAudioFrame,
} from "./codec";
import {
  GRACE_DURATION_MS,
  HEARTBEAT_INTERVAL_MS,
  OUTBOUND_RING_CAPACITY,
  RECONNECT_BASE_MS,
  RECONNECT_MAX_MS,
  WS_CLOSE_PROTOCOL_ERROR,
  WS_CLOSE_SESSION_BUSY,
  WS_CLOSE_SESSION_NOT_FOUND,
  WS_CLOSE_SUPERSEDED,
  WS_CLOSE_TOPIC_REPEAT,
  WS_CLOSE_WARMING_UP,
  isLowPowerWarning,
  parseServerMessage,
  serializeClientMessage,
  type ClientMessage,
  type ErrorMessage,
  type InfoMessage,
  type ProtocolWarning,
  type ServerMessage,
  type SessionAction,
  type SessionMode,
  type SessionStateName,
  type Speaker,
  type TimerSignalKind,
  type UtteranceStatus,
} from "./messages";

export interface WebSocketLike {
  readyState: number;
  binaryType: string;
  onopen: ((event: unknown) => void) | null;
  onmessage: ((event: { data: unknown }) => void) | null;
  onerror: ((event: unknown) => void) | null;
  onclose: ((event: { code?: number; reason?: string }) => void) | null;
  send: (data: string | Uint8Array | ArrayBuffer) => void;
  close: (code?: number, reason?: string) => void;
}

export type WebSocketFactory = (url: string) => WebSocketLike;

export interface TranscriptEntry {
  id: string;
  turnId: number;
  speaker: Speaker;
  status: UtteranceStatus;
  text: string;
  sessionStartMs: number;
  playedMs?: number;
}

export interface PartialTranscript {
  turnId: number;
  speaker: Speaker;
  text: string;
  clauseMs?: number;
}

export interface SessionSnapshot {
  connection: "idle" | "connecting" | "connected" | "reconnecting" | "closed" | "superseded";
  sessionId: string | null;
  mode: SessionMode;
  state: SessionStateName;
  sessionMs: number;
  turnId: number;
  transcript: TranscriptEntry[];
  partial: PartialTranscript | null;
  timerSignals: TimerSignalKind[];
  warnings: ProtocolWarning[];
  lowPowerWarning: boolean;
  lastError: ErrorMessage | null;
  lastInfo: InfoMessage | null;
  closeCode: number | null;
  graceRemainingS: number;
  reconnectAttempt: number;
  droppedAudioFrames: number;
  speechEnded: boolean;
  speechEvalDelivered: boolean;
  speechMetrics?: DeliveryMetrics | null;
  restoring?: boolean;
  restoringTurns?: number;
}

export function initialSnapshot(
  mode: SessionMode,
  seed: { sessionId?: string | null; sessionMs?: number; transcript?: TranscriptEntry[] } = {},
): SessionSnapshot {
  return {
    connection: "idle",
    sessionId: seed.sessionId ?? null,
    mode,
    state: "idle",
    sessionMs: seed.sessionMs ?? 0,
    turnId: 0,
    transcript: seed.transcript ?? [],
    partial: null,
    timerSignals: [],
    warnings: [],
    lowPowerWarning: false,
    lastError: null,
    lastInfo: null,
    closeCode: null,
    graceRemainingS: Math.round(GRACE_DURATION_MS / 1000),
    reconnectAttempt: 0,
    droppedAudioFrames: 0,
    speechEnded: false,
    speechEvalDelivered: false,
    speechMetrics: null,
  };
}

export interface SessionClientOptions {
  url: string;
  mode: SessionMode;
  action?: SessionAction;
  sessionId?: string;
  headphones?: boolean;
  topic?: string;
  persona?: PersonaId;
  modeConfig?: Record<string, unknown>;
  clientId?: string;
  initialTranscript?: TranscriptEntry[];
  initialSessionMs?: number;
  playback?: PlaybackOutput;
  webSocketFactory?: WebSocketFactory;
  nowMs?: () => number;
  random?: () => number;
  heartbeatIntervalMs?: number;
  reconnectBaseMs?: number;
  reconnectMaxMs?: number;
  maxWarmupRetries?: number;
  warmupRetryBaseMs?: number;
  warmupRetryMaxMs?: number;
  onAudioDown?: (frame: DecodedAudioFrame) => void;
  onServerMessage?: (message: ServerMessage) => void;
}

interface QueuedAudioFrame {
  seq: number;
  tsMs: number;
  wire: Uint8Array;
}

export type EndSessionResult = "ended" | "not_connected" | "timed_out";

const WS_CONNECTING = 0;
const WS_OPEN = 1;
const DEFAULT_MAX_WARMUP_RETRIES = 10;
const DEFAULT_WARMUP_RETRY_BASE_MS = 1500;
const DEFAULT_WARMUP_RETRY_MAX_MS = 5000;

function mergeWarnings(
  existing: ProtocolWarning[],
  incoming: ProtocolWarning[],
): ProtocolWarning[] {
  if (incoming.length === 0) return existing;
  const seen = new Set(existing.map((w) => `${w.code}:${w.message}`));
  const next = [...existing];
  for (const item of incoming) {
    const key = `${item.code}:${item.message}`;
    if (!seen.has(key)) {
      seen.add(key);
      next.push(item);
    }
  }
  return next;
}

function createClientId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `client-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function toUint8ArraySync(data: unknown): Uint8Array | null {
  if (ArrayBuffer.isView(data)) {
    return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
  }
  if (
    data !== null &&
    typeof data === "object" &&
    Object.prototype.toString.call(data) === "[object ArrayBuffer]"
  ) {
    return new Uint8Array(data as ArrayBuffer);
  }
  return null;
}

export function computeReconnectDelayMs(
  attempt: number,
  random: () => number = Math.random,
  baseMs = RECONNECT_BASE_MS,
  maxMs = RECONNECT_MAX_MS,
): number {
  const raw = Math.min(maxMs, baseMs * 2 ** Math.max(0, attempt));
  const jitter = 0.8 + random() * 0.4;
  return Math.round(raw * jitter);
}

export class SessionClient {
  private readonly url: string;
  private readonly action: SessionAction;
  private readonly topic?: string;
  private readonly persona: PersonaId;
  private readonly modeConfig?: Record<string, unknown>;
  private readonly clientId: string;
  private readonly playback: PlaybackOutput;
  private readonly ownsPlayback: boolean;
  private readonly wsFactory: WebSocketFactory;
  private readonly nowMs: () => number;
  private readonly random: () => number;
  private readonly heartbeatIntervalMs: number;
  private readonly reconnectBaseMs: number;
  private readonly reconnectMaxMs: number;
  private readonly maxWarmupRetries: number;
  private readonly warmupRetryBaseMs: number;
  private readonly warmupRetryMaxMs: number;
  private readonly onAudioDown?: (frame: DecodedAudioFrame) => void;
  private readonly onServerMessage?: (message: ServerMessage) => void;

  private headphones: boolean;
  private ws: WebSocketLike | null = null;
  private listeners = new Set<(snapshot: SessionSnapshot) => void>();

  private nextClientSeq = 1;
  private nextCtrlSeq = 1;
  private lastAckedServerSeq = 0;
  private lastAudioSeq = 0;
  private outboundRing: QueuedAudioFrame[] = [];
  private droppedGapStart: number | null = null;
  private droppedGapEnd: number | null = null;

  private minAcceptedTurnId = 0;
  private stoppedTurns = new Set<number>();

  private manuallyClosed = false;
  private pendingEnd = false;
  private pendingFinishSpeech = false;
  private hasWelcomed = false;
  private warmupAttempts = 0;
  private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
  private heartbeatTimer: ReturnType<typeof setInterval> | null = null;
  private graceTimer: ReturnType<typeof setInterval> | null = null;
  private utteranceCounter = 0;

  private snapshot: SessionSnapshot;

  constructor(options: SessionClientOptions) {
    this.url = options.url;
    this.action = options.action ?? "new";
    this.headphones = Boolean(options.headphones);
    this.topic = options.topic;
    this.persona = options.persona ?? DEFAULT_PERSONA_ID;
    this.modeConfig = options.modeConfig;
    this.clientId = options.clientId ?? createClientId();
    this.ownsPlayback = !options.playback;
    this.playback = options.playback ?? new AudioPlaybackController();
    this.wsFactory =
      options.webSocketFactory ??
      ((url: string) => new WebSocket(url) as unknown as WebSocketLike);
    this.nowMs = options.nowMs ?? (() => Date.now());
    this.random = options.random ?? Math.random;
    this.heartbeatIntervalMs = options.heartbeatIntervalMs ?? HEARTBEAT_INTERVAL_MS;
    this.reconnectBaseMs = options.reconnectBaseMs ?? RECONNECT_BASE_MS;
    this.reconnectMaxMs = options.reconnectMaxMs ?? RECONNECT_MAX_MS;
    this.maxWarmupRetries = options.maxWarmupRetries ?? DEFAULT_MAX_WARMUP_RETRIES;
    this.warmupRetryBaseMs = options.warmupRetryBaseMs ?? DEFAULT_WARMUP_RETRY_BASE_MS;
    this.warmupRetryMaxMs = options.warmupRetryMaxMs ?? DEFAULT_WARMUP_RETRY_MAX_MS;
    this.onAudioDown = options.onAudioDown;
    this.onServerMessage = options.onServerMessage;

    this.snapshot = initialSnapshot(options.mode, {
      sessionId: options.sessionId,
      sessionMs: options.initialSessionMs,
      transcript: options.initialTranscript,
    });

    this.playback.setOnTurnComplete((result) => {
      this.sendJson({
        type: "tts.playback_ack",
        ctrl_seq: this.nextCtrlSeq++,
        turn_id: result.turnId,
        played_ms: result.playedMs,
        last_chunk_idx: result.lastChunkIdx,
        end_of_turn: true,
      });
    });
  }

  getState(): SessionSnapshot {
    return this.snapshot;
  }

  subscribe(listener: (snapshot: SessionSnapshot) => void): () => void {
    this.listeners.add(listener);
    listener(this.snapshot);
    return () => {
      this.listeners.delete(listener);
    };
  }

  connect(): void {
    this.manuallyClosed = false;
    this.pendingEnd = false;
    this.warmupAttempts = 0;
    this.clearReconnectTimer();
    this.playback.prepare?.();
    this.update({ closeCode: null, lastError: null, lastInfo: null });
    this.openSocket();
  }

  takeOver(): void {
    this.manuallyClosed = false;
    this.pendingEnd = false;
    this.warmupAttempts = 0;
    this.clearReconnectTimer();
    this.playback.prepare?.();
    this.update({
      connection: "connecting",
      reconnectAttempt: 0,
      closeCode: null,
      lastError: null,
      lastInfo: null,
    });
    this.openSocket();
  }

  setHeadphones(enabled: boolean): void {
    this.headphones = enabled;
  }

  sendAudioFrame(pcm16k: Int16Array | Uint8Array, tsMs: number): number {
    const seq = this.nextClientSeq++;
    this.lastAudioSeq = seq;
    const wire = encodeAudioUp(seq, Math.max(0, Math.round(tsMs)), pcm16k);
    this.pushRing({ seq, tsMs, wire });
    if (this.ws && this.ws.readyState === WS_OPEN) {
      this.ws.send(wire);
    }
    return seq;
  }

  pause(): void {
    this.sendJson({
      type: "session.pause",
      ctrl_seq: this.nextCtrlSeq++,
      last_audio_seq: this.lastAudioSeq,
    });
  }

  resume(): void {
    this.sendJson({
      type: "session.resume",
      ctrl_seq: this.nextCtrlSeq++,
    });
  }

  end(): void {
    this.pendingFinishSpeech = false;
    this.sendJson({
      type: "session.end",
      ctrl_seq: this.nextCtrlSeq++,
      last_audio_seq: this.lastAudioSeq,
    });
  }

  endAndWait(timeoutMs = 5000): Promise<EndSessionResult> {
    if (this.snapshot.state === "ended") {
      return Promise.resolve("ended");
    }
    const socket = this.ws;
    if (!socket || (socket.readyState !== WS_OPEN && socket.readyState !== WS_CONNECTING)) {
      return Promise.resolve("not_connected");
    }
    if (socket.readyState === WS_CONNECTING) {
      this.pendingEnd = true;
    } else {
      this.end();
    }
    return this.waitForState("ended", timeoutMs).then((result) => {
      this.pendingEnd = false;
      return result === "reached" ? "ended" : result;
    });
  }

  private waitForState(
    target: SessionStateName,
    timeoutMs: number,
  ): Promise<"reached" | "timed_out" | "not_connected"> {
    return new Promise((resolve) => {
      let finished = false;
      let timer: ReturnType<typeof setTimeout> | null = null;
      let unsubscribe: (() => void) | null = null;
      const done = (result: "reached" | "timed_out" | "not_connected") => {
        if (finished) return;
        finished = true;
        if (timer !== null) clearTimeout(timer);
        unsubscribe?.();
        resolve(result);
      };
      timer = setTimeout(() => done("timed_out"), timeoutMs);
      unsubscribe = this.subscribe((snap) => {
        if (snap.state === target) {
          done("reached");
          return;
        }
        if (
          snap.connection === "closed" ||
          snap.connection === "superseded" ||
          snap.connection === "reconnecting"
        ) {
          done("not_connected");
        }
      });
    });
  }

  async endAndClose(timeoutMs = 1500): Promise<void> {
    if (this.snapshot.state !== "ended" && this.ws && this.ws.readyState === WS_OPEN) {
      await this.endAndWait(timeoutMs);
    }
    await this.close();
  }

  async pauseAndClose(timeoutMs = 1500): Promise<void> {
    const connected = this.ws !== null && this.ws.readyState === WS_OPEN;
    if (connected && this.snapshot.state.startsWith("active_")) {
      this.pause();
      await this.waitForState("paused", timeoutMs);
    }
    await this.close();
  }

  finishSpeech(): void {
    this.update({ lastError: null, lastInfo: null });
    if (!this.ws || this.ws.readyState !== WS_OPEN) {
      this.pendingFinishSpeech = true;
      return;
    }
    this.pendingFinishSpeech = false;
    this.sendJson({
      type: "toastmasters.finish_speech",
      ctrl_seq: this.nextCtrlSeq++,
      last_audio_seq: this.lastAudioSeq,
    });
  }

  sendDeviceChanged(deviceLabel: string, sampleRate: number): void {
    this.sendJson({
      type: "client.device_changed",
      ctrl_seq: this.nextCtrlSeq++,
      device_label: deviceLabel,
      sample_rate: sampleRate,
    });
  }

  async close(): Promise<void> {
    this.manuallyClosed = true;
    this.pendingEnd = false;
    this.pendingFinishSpeech = false;
    this.clearAllTimers();
    const socket = this.ws;
    this.ws = null;
    if (socket) {
      socket.onopen = null;
      socket.onmessage = null;
      socket.onerror = null;
      socket.onclose = null;
      try {
        socket.close(1000, "client_close");
      } catch {
        undefined;
      }
    }
    this.update({ connection: "closed" });
    if (this.ownsPlayback) {
      await this.playback.close();
    }
  }

  private openSocket(): void {
    this.clearHeartbeat();
    const isReconnect = this.hasWelcomed;
    this.update({ connection: isReconnect ? "reconnecting" : "connecting" });

    const socket = this.wsFactory(this.url);
    socket.binaryType = "arraybuffer";
    this.ws = socket;

    socket.onopen = () => {
      if (this.ws !== socket) return;
      this.sendHello();
      this.startHeartbeat();
      if (this.pendingEnd) {
        this.pendingEnd = false;
        this.end();
      }
    };

    socket.onmessage = (event) => {
      if (this.ws !== socket) return;
      this.handleRawMessage(event.data);
    };

    socket.onerror = () => {
      return;
    };

    socket.onclose = (event) => {
      if (this.ws !== socket) return;
      this.ws = null;
      this.clearHeartbeat();
      this.handleSocketClose(event?.code ?? 1006, event?.reason ?? "");
    };
  }

  private sendHello(): void {
    const mode: SessionAction = this.hasWelcomed || this.action === "resume" ? "resume" : "new";
    const hello: ClientMessage = {
      type: "session.hello",
      mode,
      session_mode: this.snapshot.mode,
      headphones: this.headphones,
      client_id: this.clientId,
      last_acked_server_seq: this.lastAckedServerSeq,
      ...(this.snapshot.sessionId ? { session_id: this.snapshot.sessionId } : {}),
      ...(this.topic ? { topic: this.topic } : {}),
      persona: this.persona,
      ...(this.modeConfig ? { mode_config: this.modeConfig } : {}),
    };
    this.sendJson(hello);
  }

  private handleRawMessage(data: unknown): void {
    if (typeof data === "string") {
      const msg = parseServerMessage(data);
      if (!msg) return;
      this.onServerMessage?.(msg);
      this.handleServerMessage(msg);
      return;
    }

    const syncBytes = toUint8ArraySync(data);
    if (syncBytes) {
      this.handleBinaryPayload(syncBytes);
      return;
    }

    if (typeof Blob !== "undefined" && data instanceof Blob) {
      void data.arrayBuffer().then((buf) => {
        this.handleBinaryPayload(new Uint8Array(buf));
      });
    }
  }

  private handleBinaryPayload(bytes: Uint8Array): void {
    let frame: DecodedAudioFrame;
    try {
      frame = decodeAudioFrame(bytes);
    } catch {
      return;
    }
    if (frame.msgType !== MSG_AUDIO_DOWN) return;
    this.handleAudioDown(frame);
  }

  private handleAudioDown(frame: DecodedAudioFrame): void {
    if (frame.turnId < this.minAcceptedTurnId || this.stoppedTurns.has(frame.turnId)) {
      this.update({ droppedAudioFrames: this.snapshot.droppedAudioFrames + 1 });
      return;
    }
    const accepted = this.playback.enqueueFrame(frame);
    if (!accepted) {
      this.update({ droppedAudioFrames: this.snapshot.droppedAudioFrames + 1 });
      return;
    }
    this.onAudioDown?.(frame);
  }

  private handleServerMessage(msg: ServerMessage): void {
    if ("seq" in msg && typeof msg.seq === "number" && msg.seq > this.lastAckedServerSeq) {
      this.lastAckedServerSeq = msg.seq;
      this.sendJson({ type: "ack", acked_seq: this.lastAckedServerSeq });
    }

    switch (msg.type) {
      case "session.welcome":
        this.handleWelcome(msg);
        return;
      case "session.state":
        this.minAcceptedTurnId = Math.max(this.minAcceptedTurnId, msg.turn_id);
        this.update({
          state: msg.state,
          sessionMs: msg.session_ms,
          turnId: msg.turn_id,
          mode: msg.mode,
          partial:
            msg.state === "paused" ||
            msg.state === "ended" ||
            (msg.state === "active_listening" && this.snapshot.partial?.speaker === "agent")
              ? null
              : this.snapshot.partial,
          speechEnded: msg.speech_ended ?? this.snapshot.speechEnded,
          speechEvalDelivered: msg.speech_eval_delivered ?? this.snapshot.speechEvalDelivered,
        });
        return;
      case "transcript.partial":
        this.update({
          partial: {
            turnId: msg.turn_id,
            speaker: msg.speaker,
            text: msg.text,
            ...(msg.clause_ms !== undefined ? { clauseMs: msg.clause_ms } : {}),
          },
        });
        return;
      case "transcript.final":
        this.handleTranscriptFinal(msg);
        return;
      case "timer.signal": {
        const signals = this.snapshot.timerSignals.includes(msg.signal)
          ? this.snapshot.timerSignals
          : [...this.snapshot.timerSignals, msg.signal];
        this.update({
          timerSignals: signals,
          sessionMs: Math.max(this.snapshot.sessionMs, msg.elapsed_ms),
        });
        return;
      }
      case "tts.stop": {
        this.stoppedTurns.add(msg.turn_id);
        this.minAcceptedTurnId = Math.max(this.minAcceptedTurnId, msg.turn_id + 1);
        const ack = this.playback.stop(msg.turn_id);
        this.sendJson({
          type: "tts.playback_ack",
          ctrl_seq: this.nextCtrlSeq++,
          turn_id: msg.turn_id,
          played_ms: ack.playedMs,
          last_chunk_idx: ack.lastChunkIdx,
        });
        return;
      }
      case "warning": {
        const warning: ProtocolWarning = {
          code: msg.code,
          message: msg.message,
          recoverable: msg.recoverable,
        };
        const warnings = mergeWarnings(this.snapshot.warnings, [warning]);
        this.update({
          warnings,
          lowPowerWarning: this.snapshot.lowPowerWarning || isLowPowerWarning(warning),
        });
        return;
      }
      case "error":
        this.update({ lastError: msg });
        return;
      case "info":
        this.update({ lastInfo: msg });
        return;
      case "session.restoring":
        this.update({
          restoring: msg.status === "restoring",
          restoringTurns: msg.turns,
          speechEnded: msg.speech_ended || this.snapshot.speechEnded,
          speechEvalDelivered: msg.speech_eval_delivered || this.snapshot.speechEvalDelivered,
        });
        return;
      case "speech.metrics":
        this.update({ speechMetrics: msg.metrics });
        return;
      case "ack":
        this.trimRing(msg.acked_seq);
        return;
      case "ping":
        this.sendJson({ type: "pong", wall_ts_ms: msg.wall_ts_ms });
        return;
      case "pong":
      case "summary.rolling":
      case "summary.final":
        return;
    }
  }

  private handleWelcome(msg: Extract<ServerMessage, { type: "session.welcome" }>): void {
    const shouldResume =
      !this.hasWelcomed && this.action === "resume" && msg.state === "paused" && !msg.restoring;
    this.hasWelcomed = true;
    this.warmupAttempts = 0;
    this.clearGraceTimer();
    if (this.snapshot.sessionId && this.snapshot.sessionId !== msg.session_id) {
      this.minAcceptedTurnId = 0;
      this.stoppedTurns.clear();
    }
    const warnings = mergeWarnings(this.snapshot.warnings, msg.warnings);
    const hasLowPower =
      this.snapshot.lowPowerWarning || msg.warnings.some((item) => isLowPowerWarning(item));

    if (this.outboundRing.length === 0 && msg.last_acked_client_seq >= this.nextClientSeq) {
      this.nextClientSeq = msg.last_acked_client_seq + 1;
    }
    this.lastAckedServerSeq = Math.max(this.lastAckedServerSeq, msg.server_seq);

    const lastError =
      this.snapshot.lastError?.code === "server_warming_up" ? null : this.snapshot.lastError;

    this.update({
      connection: "connected",
      sessionId: msg.session_id,
      mode: msg.mode,
      state: shouldResume ? "active_listening" : msg.state,
      sessionMs: Math.max(this.snapshot.sessionMs, msg.session_ms),
      warnings,
      lowPowerWarning: hasLowPower,
      lastError,
      closeCode: null,
      reconnectAttempt: 0,
      graceRemainingS: Math.round(GRACE_DURATION_MS / 1000),
      restoring: msg.restoring === true,
    });

    this.replayUnackedAudio(msg.last_acked_client_seq, msg.state === "paused");
    if (shouldResume) this.resume();
    if (this.pendingFinishSpeech && this.ws && this.ws.readyState === WS_OPEN) {
      this.pendingFinishSpeech = false;
      this.sendJson({
        type: "toastmasters.finish_speech",
        ctrl_seq: this.nextCtrlSeq++,
        last_audio_seq: this.lastAudioSeq,
      });
    }
  }

  private handleTranscriptFinal(msg: Extract<ServerMessage, { type: "transcript.final" }>): void {
    this.utteranceCounter += 1;
    const entry: TranscriptEntry = {
      id: msg.utterance_id !== undefined ? String(msg.utterance_id) : `utt-${this.utteranceCounter}`,
      turnId: msg.turn_id ?? this.snapshot.turnId,
      speaker: msg.speaker,
      status: msg.status,
      text: msg.text,
      sessionStartMs: msg.session_start_ms ?? this.snapshot.sessionMs,
      playedMs: msg.played_ms,
    };
    const clearPartial =
      this.snapshot.partial !== null && this.snapshot.partial.speaker === msg.speaker;
    const alreadyPresent =
      msg.utterance_id !== undefined &&
      this.snapshot.transcript.some((existing) => existing.id === entry.id);
    this.update({
      transcript: alreadyPresent ? this.snapshot.transcript : [...this.snapshot.transcript, entry],
      partial: clearPartial ? null : this.snapshot.partial,
    });
  }

  private handleSocketClose(code: number, reason = ""): void {
    if (this.snapshot.state === "active_speaking" && this.snapshot.turnId > 0) {
      this.playback.stop(this.snapshot.turnId);
    }
    if (this.manuallyClosed || this.snapshot.state === "ended") {
      this.update({ connection: "closed", closeCode: code });
      return;
    }
    if (code === WS_CLOSE_SUPERSEDED) {
      this.clearAllTimers();
      this.update({ connection: "superseded", closeCode: code });
      return;
    }
    if (code === WS_CLOSE_PROTOCOL_ERROR) {
      this.clearAllTimers();
      const lastError: ErrorMessage = this.snapshot.lastError ?? {
        type: "error",
        code: "protocol_error",
        message: reason || "Connection rejected due to a protocol error.",
        recoverable: false,
      };
      this.update({ connection: "closed", closeCode: code, lastError });
      return;
    }
    if (code === WS_CLOSE_SESSION_NOT_FOUND) {
      this.clearAllTimers();
      const lastError: ErrorMessage = this.snapshot.lastError ?? {
        type: "error",
        code: "session_not_found",
        message:
          this.action === "resume"
            ? "This session can no longer be resumed. It may have ended or been deleted."
            : "That session is no longer active on the server. Start a new session instead.",
        recoverable: false,
      };
      this.update({ connection: "closed", closeCode: code, lastError });
      return;
    }
    if (code === WS_CLOSE_TOPIC_REPEAT) {
      this.clearAllTimers();
      const lastError: ErrorMessage = this.snapshot.lastError ?? {
        type: "error",
        code: "topic_repeat",
        message: reason || "You already practised this topic. Pick a different one.",
        recoverable: false,
      };
      this.update({ connection: "closed", closeCode: code, lastError });
      return;
    }
    if (code === WS_CLOSE_SESSION_BUSY) {
      this.clearAllTimers();
      this.update({
        connection: "closed",
        closeCode: code,
        lastError: {
          type: "error",
          code: "session_busy",
          message:
            "Another session is already active on the server. Close the other tab or end that session, then reconnect.",
          recoverable: false,
        },
      });
      return;
    }
    if (code === WS_CLOSE_WARMING_UP) {
      if (reason === "models_unloaded") {
        this.clearAllTimers();
        this.update({
          connection: "closed",
          closeCode: code,
          lastError: {
            type: "error",
            code: "models_unloaded",
            message:
              "Models are unloaded. Click Load in the top bar to load them before starting a session.",
            recoverable: true,
          },
        });
        return;
      }
      const warmCode =
        reason === "models_loading" || reason === "models_unloading"
          ? reason
          : "server_warming_up";
      this.warmupAttempts += 1;
      if (this.warmupAttempts > this.maxWarmupRetries) {
        this.clearAllTimers();
        this.update({
          connection: "closed",
          closeCode: code,
          lastError: {
            type: "error",
            code: warmCode,
            message: "Server is still warming up models. Press Connect to try again.",
            recoverable: true,
          },
        });
        return;
      }
      this.update({
        connection: "reconnecting",
        closeCode: code,
        reconnectAttempt: this.warmupAttempts,
        lastError: {
          type: "error",
          code: warmCode,
          message: "Server is warming up models. Retrying automatically…",
          recoverable: true,
        },
      });
      const delayMs = computeReconnectDelayMs(
        this.warmupAttempts - 1,
        this.random,
        this.warmupRetryBaseMs,
        this.warmupRetryMaxMs,
      );
      this.clearReconnectTimer();
      this.reconnectTimer = setTimeout(() => {
        this.reconnectTimer = null;
        if (this.manuallyClosed) return;
        this.openSocket();
      }, delayMs);
      return;
    }

    const attempt = this.snapshot.reconnectAttempt;
    this.update({
      connection: "reconnecting",
      closeCode: code,
      state: this.snapshot.state === "idle" ? "idle" : "disconnected_grace",
      reconnectAttempt: attempt + 1,
    });
    if (this.hasWelcomed) {
      this.startGraceCountdown();
    }

    const delayMs = computeReconnectDelayMs(
      attempt,
      this.random,
      this.reconnectBaseMs,
      this.reconnectMaxMs,
    );
    this.clearReconnectTimer();
    this.reconnectTimer = setTimeout(() => {
      this.reconnectTimer = null;
      if (this.manuallyClosed) return;
      this.openSocket();
    }, delayMs);
  }

  private pushRing(item: QueuedAudioFrame): void {
    if (this.outboundRing.length >= OUTBOUND_RING_CAPACITY) {
      const evicted = this.outboundRing.shift();
      if (evicted) {
        if (this.droppedGapStart === null) this.droppedGapStart = evicted.seq;
        this.droppedGapEnd = evicted.seq;
      }
    }
    this.outboundRing.push(item);
  }

  private trimRing(ackedSeq: number): void {
    if (ackedSeq <= 0 || this.outboundRing.length === 0) return;
    while (this.outboundRing.length > 0 && this.outboundRing[0].seq <= ackedSeq) {
      this.outboundRing.shift();
    }
  }

  private replayUnackedAudio(replayFloorSeq: number, pausedDrain: boolean): void {
    if (this.droppedGapStart !== null && this.droppedGapEnd !== null) {
      this.sendJson({
        type: "client.audio_gap",
        ctrl_seq: this.nextCtrlSeq++,
        from_seq: this.droppedGapStart,
        to_seq: this.droppedGapEnd,
      });
      this.droppedGapStart = null;
      this.droppedGapEnd = null;
    }
    let replayedMax = 0;
    for (const item of this.outboundRing) {
      if (item.seq <= replayFloorSeq) continue;
      if (this.ws && this.ws.readyState === WS_OPEN) {
        this.ws.send(item.wire);
        replayedMax = item.seq;
      }
    }
    if (pausedDrain && replayedMax > 0) {
      this.sendJson({
        type: "session.pause",
        ctrl_seq: this.nextCtrlSeq++,
        last_audio_seq: replayedMax,
      });
    }
  }

  private sendJson(message: ClientMessage): void {
    if (!this.ws || this.ws.readyState !== WS_OPEN) return;
    this.ws.send(serializeClientMessage(message));
  }

  private startHeartbeat(): void {
    this.clearHeartbeat();
    if (this.heartbeatIntervalMs <= 0) return;
    this.heartbeatTimer = setInterval(() => {
      this.sendJson({ type: "ping", wall_ts_ms: this.nowMs() });
    }, this.heartbeatIntervalMs);
  }

  private startGraceCountdown(): void {
    if (this.graceTimer !== null) return;
    this.graceTimer = setInterval(() => {
      const next = Math.max(0, this.snapshot.graceRemainingS - 1);
      this.update({ graceRemainingS: next });
      if (next === 0) {
        this.clearGraceTimer();
      }
    }, 1000);
  }

  private clearReconnectTimer(): void {
    if (this.reconnectTimer !== null) {
      clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
  }

  private clearHeartbeat(): void {
    if (this.heartbeatTimer !== null) {
      clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }

  private clearGraceTimer(): void {
    if (this.graceTimer !== null) {
      clearInterval(this.graceTimer);
      this.graceTimer = null;
    }
  }

  private clearAllTimers(): void {
    this.clearReconnectTimer();
    this.clearHeartbeat();
    this.clearGraceTimer();
  }

  private update(patch: Partial<SessionSnapshot>): void {
    this.snapshot = { ...this.snapshot, ...patch };
    for (const listener of this.listeners) {
      listener(this.snapshot);
    }
  }
}

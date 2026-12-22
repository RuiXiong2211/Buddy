import type { SessionMode } from "../protocol/messages";
import { isAbortError } from "../utils/errors";
import type { PersonaId } from "./personas";
import { formatClock } from "../utils/format";
import { parseSseStream } from "./sse";
import {
  ChatApiError,
  ModelsApiError,
  type ChatMessage,
  type ChatRequestOptions,
  type ChatStreamEvent,
  type CheckTopicRequest,
  type CheckTopicResponse,
  type CreateImageReviewRequest,
  type DeliveryMetrics,
  type DiagramAnalysis,
  type GenerateTopicRequest,
  type GenerateTopicResponse,
  type ImageReviewItem,
  type ImageReviewRequest,
  type ImageReviewResponse,
  type ImportSessionResult,
  type ModelsBusyReason,
  type ModelsState,
  type ModelsStatus,
  type PillTone,
  type AudioCompressionStatus,
  type AudioFormat,
  type RestoreInfo,
  type SaveWorkspaceRequest,
  type Scorecard,
  type ScoringStatus,
  type SearchResponse,
  type SessionAudio,
  type SessionDetail,
  type SessionListItem,
  type SessionStatus,
  type SuggestTopicsRequest,
  type SuggestTopicsResponse,
  type SessionScores,
  type SystemDesignDetail,
  type SystemDesignTurn,
  type SystemHealth,
  type ToastmastersDetail,
  type ToastmastersTurn,
  type VoiceAgentApi,
  type WrittenEvaluation,
} from "./types";

interface ServerSessionSummary {
  id: string;
  mode: SessionMode;
  title: string;
  started_at: string;
  ended_at: string | null;
  active_duration_ms: number;
  status: string;
  turns: number;
  persona?: string;
  resumable?: boolean;
  scores?: SessionScores;
  words_per_minute?: number;
}

interface ServerTranscriptEntry {
  speaker: "user" | "agent";
  text: string;
  status: "final" | "interrupted";
  turn_id: number;
  played_ms: number | null;
  at_ms: number;
  audio_start_ms?: number;
  audio_end_ms?: number;
}

interface ServerAudioBlock {
  recorded?: boolean;
  duration_ms?: number;
  compression?: { status?: string };
  formats?: string[];
}

interface ServerSessionDetail extends ServerSessionSummary {
  schema_version: number;
  topic: string;
  transcript: ServerTranscriptEntry[];
  notes: string;
  diagram: unknown | null;
  has_diagram_png?: boolean;
  diagram_analysis?: DiagramAnalysis;
  scorecard?: Scorecard;
  metrics?: DeliveryMetrics;
  speech_eval_delivered?: boolean;
  written_evaluation?: WrittenEvaluation;
  audio?: ServerAudioBlock;
  mode_config?: { preset?: unknown; timing_chimes?: unknown; drill?: { minutes?: unknown } };
}

function normalizeScoringStatus(raw: unknown): ScoringStatus {
  if (
    raw === "none" ||
    raw === "pending" ||
    raw === "running" ||
    raw === "done" ||
    raw === "failed" ||
    raw === "skipped"
  ) {
    return raw;
  }
  return "none";
}

function normalizeScorecard(raw: Scorecard | undefined): Scorecard {
  if (!raw || typeof raw !== "object") return { status: "none" };
  return { ...raw, status: normalizeScoringStatus(raw.status) };
}

function normalizeWrittenEval(raw: WrittenEvaluation | undefined): WrittenEvaluation {
  if (!raw || typeof raw !== "object") return { status: "none" };
  return { ...raw, status: normalizeScoringStatus(raw.status) };
}

function normalizeStatus(raw: string): SessionStatus {
  if (raw === "ended" || raw === "in_progress" || raw === "paused" || raw === "abandoned") {
    return raw;
  }
  return "ended";
}

function statusPillFor(status: SessionStatus): [PillTone, string] {
  if (status === "in_progress" || status === "active" || status === "live") {
    return ["accent", "In progress"];
  }
  if (status === "paused") return ["warn", "Paused"];
  if (status === "abandoned") return ["warn", "Abandoned"];
  return ["ok", "Ended"];
}

export function formatSessionTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  try {
    return new Intl.DateTimeFormat("en-GB", {
      day: "numeric",
      month: "short",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      hour12: false,
    }).format(date);
  } catch {
    return iso;
  }
}

function toListItem(raw: ServerSessionSummary): SessionListItem {
  const status = normalizeStatus(raw.status);
  const durationSeconds = Math.max(0, Math.round((raw.active_duration_ms || 0) / 1000));
  const turns = Math.max(0, raw.turns || 0);
  const resumable = raw.resumable === true;
  const pace =
    typeof raw.words_per_minute === "number"
      ? ` · ${Math.round(raw.words_per_minute)} words per minute`
      : "";
  const turnLabel = `${turns} ${turns === 1 ? "turn" : "turns"}`;
  return {
    id: raw.id,
    mode: raw.mode,
    title: raw.title,
    when: formatSessionTimestamp(raw.started_at),
    dur: formatClock(durationSeconds),
    durationSeconds,
    status,
    pill: statusPillFor(status),
    stat: resumable ? `${turnLabel} · Paused. Resume it or delete it.` : `${turnLabel}${pace}`,
    snip: "",
    startedAt: raw.started_at,
    endedAt: raw.ended_at,
    turns,
    resumable,
    ...(raw.scores ? { scores: raw.scores } : {}),
    ...(typeof raw.persona === "string" && raw.persona.trim()
      ? { persona: raw.persona.trim() }
      : {}),
    isMock: false,
  };
}

const COMPRESSION_STATUSES: AudioCompressionStatus[] = [
  "none",
  "pending",
  "running",
  "done",
  "failed",
];

function toSessionAudio(raw: ServerAudioBlock | undefined, base: string): SessionAudio {
  const status = raw?.compression?.status as AudioCompressionStatus | undefined;
  const formats = (raw?.formats ?? []).filter(
    (item): item is AudioFormat => item === "opus" || item === "wav",
  );
  const urls: SessionAudio["urls"] = {};
  for (const format of formats) urls[format] = `${base}/audio?format=${format}`;
  return {
    recorded: raw?.recorded === true,
    durationSeconds: Math.max(0, (raw?.duration_ms ?? 0) / 1000),
    compression: status && COMPRESSION_STATUSES.includes(status) ? status : "none",
    formats,
    urls,
  };
}

function audioSpan(entry: ServerTranscriptEntry): { audioStart?: number; audioEnd?: number } {
  if (typeof entry.audio_start_ms !== "number" || typeof entry.audio_end_ms !== "number") {
    return {};
  }
  return { audioStart: entry.audio_start_ms / 1000, audioEnd: entry.audio_end_ms / 1000 };
}

function interruptedNote(entry: ServerTranscriptEntry): string | undefined {
  if (entry.status !== "interrupted") return undefined;
  if (typeof entry.played_ms === "number" && entry.played_ms >= 0) {
    return `Interrupted at ${(entry.played_ms / 1000).toFixed(1)} s`;
  }
  return "Interrupted";
}

function toSystemDesignTurn(entry: ServerTranscriptEntry): SystemDesignTurn {
  const isAgent = entry.speaker === "agent";
  const interrupted = entry.status === "interrupted";
  return {
    who: isAgent ? "Agent" : "You",
    at: Math.max(0, Math.round((entry.at_ms || 0) / 1000)),
    kind: isAgent ? (interrupted ? "agent cut" : "agent") : undefined,
    cut: interrupted && typeof entry.played_ms === "number" ? entry.played_ms / 1000 : undefined,
    text: entry.text,
    note: interruptedNote(entry),
    ...audioSpan(entry),
  };
}

function toToastmastersTurn(entry: ServerTranscriptEntry): ToastmastersTurn {
  const isAgent = entry.speaker === "agent";
  const interrupted = entry.status === "interrupted";
  return {
    who: isAgent ? "Agent" : "You",
    at: Math.max(0, Math.round((entry.at_ms || 0) / 1000)),
    kind: isAgent ? (interrupted ? "agent cut" : "agent") : undefined,
    cut: interrupted && typeof entry.played_ms === "number" ? entry.played_ms / 1000 : undefined,
    segs: [["t", entry.text]],
    note: interruptedNote(entry),
    ...audioSpan(entry),
  };
}

function toSpeechSetup(
  data: ServerSessionDetail,
): Pick<ToastmastersDetail, "preset" | "timingChimes"> {
  const preset = data.mode_config?.preset;
  const timingChimes = data.mode_config?.timing_chimes;
  return {
    ...(preset === "tm_standard" || preset === "tm_topics" ? { preset } : {}),
    ...(typeof timingChimes === "boolean" ? { timingChimes } : {}),
  };
}

function toRestoreInfo(data: ServerSessionDetail, transcript: ServerTranscriptEntry[]): RestoreInfo {
  const drillMinutes = data.mode_config?.drill?.minutes;
  return {
    topic: data.topic || data.title,
    ...toSpeechSetup(data),
    ...(typeof drillMinutes === "number" ? { drillMinutes } : {}),
    activeDurationMs: Math.max(0, data.active_duration_ms || 0),
    turns: transcript.map((entry) => ({
      speaker: entry.speaker,
      text: entry.text,
      status: entry.status,
      turnId: entry.turn_id,
      atMs: Math.max(0, entry.at_ms || 0),
      ...(typeof entry.played_ms === "number" ? { playedMs: entry.played_ms } : {}),
    })),
  };
}

function normalizeDiagramAnalysis(raw?: DiagramAnalysis): DiagramAnalysis {
  if (!raw || typeof raw.status !== "string") {
    return { status: "none" };
  }
  return raw;
}

async function readModelsError(resp: Response, fallback: string): Promise<ModelsApiError> {
  let code = "request_failed";
  let msg = fallback;
  let availableGb: number | undefined;
  let requiredGb: number | undefined;
  try {
    const data = (await resp.json()) as {
      code?: unknown;
      message?: unknown;
      detail?: unknown;
      available_gb?: unknown;
      required_gb?: unknown;
    };
    if (typeof data.code === "string" && data.code) code = data.code;
    if (typeof data.message === "string" && data.message.trim()) msg = data.message;
    else if (typeof data.detail === "string" && data.detail.trim()) msg = data.detail;
    if (typeof data.available_gb === "number") availableGb = data.available_gb;
    if (typeof data.required_gb === "number") requiredGb = data.required_gb;
  } catch {
    undefined;
  }
  return new ModelsApiError(code, msg, resp.status, { availableGb, requiredGb });
}

async function readErrorMessage(resp: Response, fallback: string): Promise<string> {
  try {
    const data = (await resp.json()) as { detail?: unknown };
    if (typeof data.detail === "string" && data.detail.trim()) {
      return data.detail;
    }
  } catch {
    undefined;
  }
  return fallback;
}

export class HttpApi implements VoiceAgentApi {
  readonly baseUrl: string;
  private readonly fetchImpl?: typeof fetch;
  private readonly random: () => number;

  constructor(baseUrl = "", fetchImpl?: typeof fetch, random: () => number = Math.random) {
    this.baseUrl = baseUrl;
    this.fetchImpl = fetchImpl;
    this.random = random;
  }

  private runFetch(input: string, init?: RequestInit): Promise<Response> {
    const fn = this.fetchImpl ?? globalThis.fetch;
    return fn(input, init);
  }

  async listSessions(
    mode?: SessionMode,
    options?: { signal?: AbortSignal },
  ): Promise<SessionListItem[]> {
    const query = mode ? `?mode=${encodeURIComponent(mode)}` : "";
    const resp = await this.runFetch(`${this.baseUrl}/api/sessions${query}`, {
      credentials: "same-origin",
      signal: options?.signal,
    });
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Failed to load sessions (${resp.status})`));
    }
    const items = (await resp.json()) as ServerSessionSummary[];
    return items.map(toListItem);
  }

  async getSession(id: string): Promise<SessionDetail | null> {
    const resp = await this.runFetch(`${this.baseUrl}/api/sessions/${encodeURIComponent(id)}`, {
      credentials: "same-origin",
    });
    if (resp.status === 404) return null;
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Failed to load session (${resp.status})`));
    }
    const data = (await resp.json()) as ServerSessionDetail;
    const session = toListItem(data);
    const hasDiagramPng = Boolean(data.has_diagram_png);
    const diagramPngUrl = hasDiagramPng
      ? `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}/diagram.png`
      : null;
    const diagramAnalysis = normalizeDiagramAnalysis(data.diagram_analysis);
    const transcript = Array.isArray(data.transcript) ? data.transcript : [];
    const audio = toSessionAudio(data.audio, `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}`);

    if (data.mode === "toastmasters") {
      const tmDetail: ToastmastersDetail = {
        mode: "toastmasters",
        session,
        dateLabel: session.when,
        ...toSpeechSetup(data),
        presetLabel: `${transcript.length} ${transcript.length === 1 ? "turn" : "turns"}`,
        statusPill: session.pill,
        timingSource: "nemotron_stream",
        speechDurationLabel: session.dur,
        timingSummary: "",
        timingWindowPercent: { left: 0, width: 0, marker: 0 },
        timingScaleLabels: [],
        overallWpm: 0,
        articulationWpm: 0,
        fillerTotal: 0,
        fillerRatePerMin: 0,
        longPauseCount: 0,
        wpmBuckets: [],
        paceSummary: "",
        fillers: [],
        pauses: [],
        turns: transcript.map(toToastmastersTurn),
        writtenEval: { commend1: "", recommendations: [], commend2: "" },
        turnCount: transcript.length,
        notes: typeof data.notes === "string" ? data.notes : "",
        diagramSnapshot: data.diagram ?? null,
        hasDiagramPng,
        diagramPngUrl,
        diagramAnalysis,
        metrics: data.metrics ?? null,
        speechEvalDelivered: Boolean(data.speech_eval_delivered),
        writtenEvaluation: normalizeWrittenEval(data.written_evaluation),
        audio,
        ...(session.resumable ? { restore: toRestoreInfo(data, transcript) } : {}),
        isMock: false,
      };
      return tmDetail;
    }

    const sdDetail: SystemDesignDetail = {
      mode: "system_design",
      session,
      dateLabel: session.when,
      turnCount: transcript.length,
      statusPill: session.pill,
      turns: transcript.map(toSystemDesignTurn),
      overallLabel: "",
      overallTone: "ok",
      overallSummary: "",
      axes: [],
      drills: [],
      notes: typeof data.notes === "string" ? data.notes : "",
      diagramSnapshot: data.diagram ?? null,
      hasDiagramPng,
      diagramPngUrl,
      diagramAnalysis,
      scorecard: normalizeScorecard(data.scorecard),
      audio,
      ...(session.resumable ? { restore: toRestoreInfo(data, transcript) } : {}),
      isMock: false,
    };
    return sdDetail;
  }

  async getSessionAudio(id: string): Promise<SessionAudio | null> {
    const resp = await this.runFetch(`${this.baseUrl}/api/sessions/${encodeURIComponent(id)}`, {
      credentials: "same-origin",
    });
    if (!resp.ok) return null;
    const data = (await resp.json()) as ServerSessionDetail;
    return toSessionAudio(data.audio, `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}`);
  }

  async deleteSession(id: string): Promise<void> {
    const resp = await this.runFetch(`${this.baseUrl}/api/sessions/${encodeURIComponent(id)}`, {
      method: "DELETE",
      credentials: "same-origin",
    });
    if (resp.status === 204 || resp.ok) return;
    if (resp.status === 409) {
      throw new Error("Cannot delete a session while it is in progress.");
    }
    if (resp.status === 404) {
      throw new Error(`Session not found: ${id}`);
    }
    throw new Error(await readErrorMessage(resp, `Failed to delete session (${resp.status})`));
  }

  async saveWorkspace(id: string, payload: SaveWorkspaceRequest): Promise<void> {
    const body: Record<string, unknown> = {
      notes: payload.notes,
      diagram: payload.diagram ?? null,
    };
    if (typeof payload.diagramPng === "string" && payload.diagramPng.length > 0) {
      body.diagram_png = payload.diagramPng;
    }
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}/workspace`,
      {
        method: "PUT",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      },
    );
    if (resp.status === 204 || resp.ok) return;
    throw new Error(await readErrorMessage(resp, `Failed to save workspace (${resp.status})`));
  }

  async retryDiagramAnalysis(id: string): Promise<DiagramAnalysis> {
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}/diagram-analysis/retry`,
      {
        method: "POST",
        credentials: "same-origin",
      },
    );
    if (!resp.ok) {
      throw await readModelsError(resp, `Failed to retry diagram analysis (${resp.status})`);
    }
    const data = (await resp.json().catch(() => ({ status: "pending" }))) as DiagramAnalysis;
    return normalizeDiagramAnalysis(data);
  }

  async retryScorecard(id: string): Promise<Scorecard> {
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}/scorecard/retry`,
      {
        method: "POST",
        credentials: "same-origin",
      },
    );
    if (!resp.ok) {
      throw await readModelsError(resp, `Failed to retry scorecard (${resp.status})`);
    }
    const data = (await resp.json().catch(() => ({ status: "pending" }))) as Scorecard;
    return normalizeScorecard(data);
  }

  async retryWrittenEvaluation(id: string): Promise<WrittenEvaluation> {
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}/written-evaluation/retry`,
      {
        method: "POST",
        credentials: "same-origin",
      },
    );
    if (!resp.ok) {
      throw await readModelsError(resp, `Failed to retry written evaluation (${resp.status})`);
    }
    const data = (await resp.json().catch(() => ({ status: "pending" }))) as WrittenEvaluation;
    return normalizeWrittenEval(data);
  }

  async suggestTopics(req: SuggestTopicsRequest): Promise<SuggestTopicsResponse> {
    const params = new URLSearchParams({ mode: req.mode });
    if (req.mode === "toastmasters" && req.preset) {
      params.set("preset", req.preset);
    }
    if (typeof req.count === "number") {
      params.set("count", String(req.count));
    }
    const resp = await this.runFetch(
      `${this.baseUrl}/api/topics/suggestions?${params.toString()}`,
      { credentials: "same-origin", signal: req.signal },
    );
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Failed to load suggestions (${resp.status})`));
    }
    const data = (await resp.json()) as { topics?: unknown };
    const topics = Array.isArray(data.topics)
      ? data.topics.filter((item): item is string => typeof item === "string")
      : [];
    return { topics };
  }

  async generateTopic(req: GenerateTopicRequest): Promise<GenerateTopicResponse> {
    const body: Record<string, unknown> = { mode: req.mode };
    if (req.mode === "toastmasters" && req.preset) {
      body.preset = req.preset;
    }
    if (req.theme && req.theme.trim()) {
      body.theme = req.theme.trim();
    }
    if (req.suggestion && req.suggestion.trim()) {
      body.suggestion = req.suggestion.trim();
    }
    const resp = await this.runFetch(`${this.baseUrl}/api/topics/generate`, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (resp.ok) {
      const data = (await resp.json()) as { topic?: unknown; source?: unknown };
      if (typeof data.topic !== "string" || !data.topic.trim()) {
        throw new Error("Couldn't write a new topic, try again or type one");
      }
      return {
        topic: data.topic,
        source: data.source === "list" ? "list" : "model",
      };
    }
    const errBody = (await resp.json().catch(() => ({}))) as {
      code?: unknown;
      error?: unknown;
      message?: unknown;
      detail?: unknown;
    };
    const errCode = typeof errBody.code === "string" ? errBody.code : "";
    if (resp.status === 503 || (resp.status === 409 && errCode === "live_session")) {
      const suggested = await this.suggestTopics({
        mode: req.mode,
        preset: req.preset,
        count: 6,
      });
      if (suggested.topics.length === 0) {
        throw new Error("Couldn't write a new topic, try again or type one");
      }
      const index = Math.floor(this.random() * suggested.topics.length) % suggested.topics.length;
      return {
        topic: suggested.topics[index],
        source: "list",
        fallbackReason: resp.status === 503 ? "warming_up" : "live_session",
      };
    }
    const msg =
      (typeof errBody.error === "string" && errBody.error.trim()) ||
      (typeof errBody.message === "string" && errBody.message.trim()) ||
      (typeof errBody.detail === "string" && errBody.detail.trim()) ||
      "Couldn't write a new topic, try again or type one";
    throw new Error(msg);
  }

  async checkTopic(req: CheckTopicRequest): Promise<CheckTopicResponse> {
    const trimmed = req.topic.trim();
    if (!trimmed) return { ok: true };
    const body: Record<string, unknown> = { mode: req.mode, topic: trimmed };
    if (req.mode === "toastmasters" && req.preset) {
      body.preset = req.preset;
    }
    const resp = await this.runFetch(`${this.baseUrl}/api/topics/check`, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Failed to check topic (${resp.status})`));
    }
    const data = (await resp.json()) as {
      ok?: unknown;
      session_id?: unknown;
      matched_title?: unknown;
      started_at?: unknown;
    };
    if (data.ok === true) return { ok: true };
    const startedAt = typeof data.started_at === "string" ? data.started_at : undefined;
    return {
      ok: false,
      session_id: typeof data.session_id === "string" ? data.session_id : undefined,
      matched_title: typeof data.matched_title === "string" ? data.matched_title : undefined,
      started_at: startedAt,
      when: startedAt ? formatSessionTimestamp(startedAt) : "an earlier session",
    };
  }

  async getHealth(options?: { signal?: AbortSignal }): Promise<SystemHealth> {
    try {
      const resp = await this.runFetch(`${this.baseUrl}/health`, {
        credentials: "same-origin",
        signal: options?.signal,
      });
      const data = (await resp.json().catch(() => ({}))) as {
        status?: string;
        ready?: boolean;
        reason?: string;
        models?: ModelsState;
        busy_reason?: ModelsBusyReason | null;
      };
      const ready = resp.ok && (data.ready === true || data.status === "ok");
      const notReadyLabel =
        data.busy_reason === "analysis_running" || data.reason === "analyzing_diagram"
          ? "Analysing your diagram, back in about a minute"
          : data.reason === "scoring_session"
            ? "Scoring your session, back in about a minute"
            : data.reason === "models_unloaded"
              ? "Unloaded"
              : data.reason === "models_loading"
                ? "Loading…"
                : data.reason === "models_unloading"
                  ? "Unloading…"
                  : "Warming up…";
      return {
        lowPowerMode: false,
        databaseRunning: true,
        modelsReady: ready,
        modelsState: data.models,
        busyReason: data.busy_reason ?? null,
        reason: data.reason,
        modelsLoaded: ready ? "Ready" : notReadyLabel,
        memoryFree: "Local",
        diskFree: "Local disk",
      };
    } catch (err) {
      if (options?.signal?.aborted || isAbortError(err)) {
        throw err;
      }
      return {
        lowPowerMode: false,
        databaseRunning: false,
        modelsReady: false,
        modelsLoaded: "Server unreachable",
        memoryFree: "Unknown",
        diskFree: "Unknown",
      };
    }
  }

  async getModelsStatus(options?: { signal?: AbortSignal }): Promise<ModelsStatus> {
    const resp = await this.runFetch(`${this.baseUrl}/api/models`, {
      credentials: "same-origin",
      signal: options?.signal,
    });
    if (!resp.ok) {
      throw await readModelsError(resp, `Failed to load model status (${resp.status})`);
    }
    return (await resp.json()) as ModelsStatus;
  }

  async loadModels(options?: { force?: boolean }): Promise<ModelsStatus> {
    const resp = await this.runFetch(`${this.baseUrl}/api/models/load`, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(options?.force ? { force: true } : {}),
    });
    if (!resp.ok) {
      throw await readModelsError(resp, `Failed to load models (${resp.status})`);
    }
    return (await resp.json()) as ModelsStatus;
  }

  async unloadModels(): Promise<ModelsStatus> {
    const resp = await this.runFetch(`${this.baseUrl}/api/models/unload`, {
      method: "POST",
      credentials: "same-origin",
    });
    if (!resp.ok) {
      throw await readModelsError(resp, `Failed to unload models (${resp.status})`);
    }
    return (await resp.json()) as ModelsStatus;
  }

  async updateModelsSettings(idleUnloadS: number): Promise<ModelsStatus> {
    const resp = await this.runFetch(`${this.baseUrl}/api/models/settings`, {
      method: "PUT",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ idle_unload_s: idleUnloadS }),
    });
    if (!resp.ok) {
      throw await readModelsError(resp, `Failed to update model settings (${resp.status})`);
    }
    return (await resp.json()) as ModelsStatus;
  }

  async reviewImage(_req: ImageReviewRequest): Promise<ImageReviewResponse> {
    throw new Error("Image review arrives in phase P2.");
  }

  async chatHistory(id: string): Promise<ChatMessage[]> {
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}/chat`,
      { credentials: "same-origin" },
    );
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Failed to load chat (${resp.status})`));
    }
    const items = (await resp.json()) as ChatMessage[];
    return Array.isArray(items) ? items : [];
  }

  async clearChat(id: string): Promise<void> {
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}/chat`,
      {
        method: "DELETE",
        credentials: "same-origin",
      },
    );
    if (resp.status === 204 || resp.ok) return;
    throw new Error(await readErrorMessage(resp, `Failed to clear chat (${resp.status})`));
  }

  async previewPersona(personaId: PersonaId): Promise<Blob> {
    const resp = await this.runFetch(
      `${this.baseUrl}/api/personas/${encodeURIComponent(personaId)}/preview`,
      {
        method: "POST",
        credentials: "same-origin",
      },
    );
    if (!resp.ok) {
      let msg = `Voice preview unavailable (${resp.status})`;
      try {
        const data = (await resp.json()) as { message?: unknown; detail?: unknown };
        if (typeof data.message === "string" && data.message.trim()) {
          msg = data.message;
        } else if (typeof data.detail === "string" && data.detail.trim()) {
          msg = data.detail;
        }
      } catch {
        undefined;
      }
      throw new Error(msg);
    }
    return resp.blob();
  }

  async *chat(
    id: string,
    message: string,
    options?: ChatRequestOptions,
  ): AsyncIterable<ChatStreamEvent> {
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}/chat`,
      {
        method: "POST",
        credentials: "same-origin",
        headers: {
          "Content-Type": "application/json",
          Accept: "text/event-stream",
        },
        body: JSON.stringify({
          message,
          thinking: options?.thinking ?? true,
        }),
        signal: options?.signal,
      },
    );
    if (!resp.ok) {
      let code = "request_failed";
      let errMsg = `Chat request failed (${resp.status})`;
      try {
        const data = (await resp.json()) as { code?: unknown; message?: unknown; detail?: unknown };
        if (typeof data.code === "string" && data.code) {
          code = data.code;
        }
        if (typeof data.message === "string" && data.message.trim()) {
          errMsg = data.message;
        } else if (typeof data.detail === "string" && data.detail.trim()) {
          errMsg = data.detail;
        }
      } catch {
        undefined;
      }
      throw new ChatApiError(code, errMsg, resp.status);
    }
    if (!resp.body) {
      throw new ChatApiError("stream_unavailable", "Chat stream unavailable.", resp.status);
    }
    for await (const raw of parseSseStream(resp.body, options?.signal)) {
      let parsed: Record<string, unknown>;
      try {
        parsed = JSON.parse(raw.data) as Record<string, unknown>;
      } catch {
        continue;
      }
      if (raw.event === "thinking" && typeof parsed.text === "string") {
        yield { type: "thinking", text: parsed.text };
      } else if (raw.event === "answer" && typeof parsed.text === "string") {
        yield { type: "answer", text: parsed.text };
      } else if (raw.event === "done") {
        yield {
          type: "done",
          message_id: typeof parsed.message_id === "string" ? parsed.message_id : "",
          thinking_ms: typeof parsed.thinking_ms === "number" ? parsed.thinking_ms : null,
          answer_tokens: typeof parsed.answer_tokens === "number" ? parsed.answer_tokens : 0,
          truncated: Boolean(parsed.truncated),
          truncated_context: Boolean(parsed.truncated_context),
        };
      } else if (raw.event === "error") {
        yield {
          type: "error",
          code: typeof parsed.code === "string" ? parsed.code : "generation_failed",
          message:
            typeof parsed.message === "string" ? parsed.message : "Chat generation failed.",
        };
      }
    }
  }

  async searchSessions(
    query: string,
    options?: { mode?: SessionMode; limit?: number; signal?: AbortSignal },
  ): Promise<SearchResponse> {
    const params = new URLSearchParams();
    params.set("q", query);
    if (options?.mode) params.set("mode", options.mode);
    if (options?.limit) params.set("limit", String(options.limit));
    const resp = await this.runFetch(`${this.baseUrl}/api/search?${params.toString()}`, {
      credentials: "same-origin",
      signal: options?.signal,
    });
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Search failed (${resp.status})`));
    }
    const raw = (await resp.json()) as {
      hits?: SearchResponse["hits"];
      sessions?: Record<string, ServerSessionSummary>;
    };
    const sessions: Record<string, SessionListItem> = {};
    if (raw.sessions && typeof raw.sessions === "object") {
      for (const [sid, item] of Object.entries(raw.sessions)) {
        sessions[sid] = toListItem(item);
      }
    }
    return {
      hits: Array.isArray(raw.hits) ? raw.hits : [],
      sessions,
    };
  }

  exportSessionUrl(id: string): string {
    return `${this.baseUrl}/api/sessions/${encodeURIComponent(id)}/export`;
  }

  async importSession(
    fileOrJson: File | string,
    options?: { asCopy?: boolean },
  ): Promise<ImportSessionResult> {
    const body = typeof fileOrJson === "string" ? fileOrJson : await fileOrJson.text();
    const qs = options?.asCopy ? "?as_copy=1" : "";
    const resp = await this.runFetch(`${this.baseUrl}/api/sessions/import${qs}`, {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body,
    });
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Import failed (${resp.status})`));
    }
    const raw = (await resp.json()) as { id: string; created: boolean };
    return { id: raw.id, created: Boolean(raw.created) };
  }

  async listImageReviews(sessionId: string): Promise<ImageReviewItem[]> {
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(sessionId)}/image-reviews`,
      { credentials: "same-origin" },
    );
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Could not load image reviews (${resp.status})`));
    }
    const items = (await resp.json()) as ImageReviewItem[];
    return Array.isArray(items)
      ? items.map((item) => ({ ...item, image_url: `${this.baseUrl}${item.image_url}` }))
      : [];
  }

  async createImageReview(
    sessionId: string,
    req: CreateImageReviewRequest,
  ): Promise<ImageReviewItem> {
    const form = new FormData();
    if (req.useSessionDiagram) {
      form.append("use_session_diagram", "true");
    } else if (req.file) {
      form.append("file", req.file);
    }
    if (req.question !== undefined && req.question.trim()) {
      form.append("question", req.question.trim());
    }
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(sessionId)}/image-reviews`,
      {
        method: "POST",
        credentials: "same-origin",
        body: form,
      },
    );
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Image review failed (${resp.status})`));
    }
    const item = (await resp.json()) as ImageReviewItem;
    return { ...item, image_url: `${this.baseUrl}${item.image_url}` };
  }

  async deleteImageReview(sessionId: string, imageId: string): Promise<void> {
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(sessionId)}/image-reviews/${encodeURIComponent(imageId)}`,
      {
        method: "DELETE",
        credentials: "same-origin",
      },
    );
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Could not delete image review (${resp.status})`));
    }
  }

  async retryImageReview(sessionId: string, imageId: string): Promise<ImageReviewItem> {
    const resp = await this.runFetch(
      `${this.baseUrl}/api/sessions/${encodeURIComponent(sessionId)}/image-reviews/${encodeURIComponent(imageId)}/retry`,
      {
        method: "POST",
        credentials: "same-origin",
      },
    );
    if (!resp.ok) {
      throw new Error(await readErrorMessage(resp, `Could not retry image review (${resp.status})`));
    }
    const item = (await resp.json()) as ImageReviewItem;
    return { ...item, image_url: `${this.baseUrl}${item.image_url}` };
  }
}

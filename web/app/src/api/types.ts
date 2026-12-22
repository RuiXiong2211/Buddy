import type { SessionMode } from "../protocol/messages";
import type { PersonaId } from "./personas";

export type ToastmastersPreset = "tm_standard" | "tm_topics";

export type PillTone = "ok" | "warn" | "accent" | "bad";

export type SessionStatus = "ended" | "paused" | "active" | "in_progress" | "live" | "abandoned";

export function isSessionInProgress(status: SessionStatus): boolean {
  return status === "in_progress";
}

export type DiagramAnalysisStatus = "none" | "pending" | "running" | "done" | "failed";

export interface DiagramAnalysis {
  status: DiagramAnalysisStatus;
  text?: string;
  error?: string;
  model?: string;
  finished_at?: string;
}

export type ScoringStatus = "none" | "pending" | "running" | "done" | "failed" | "skipped";

export type ScorecardAxisId =
  | "requirements"
  | "capacity"
  | "api_data"
  | "scaling"
  | "tradeoffs"
  | "communication";

export type OverallBar = "below" | "borderline" | "meets" | "exceeds";

export interface ScorecardEvidence {
  turn: number;
  quote: string;
}

export interface ScorecardAxisItem {
  id: ScorecardAxisId;
  covered: boolean;
  score: number | null;
  summary: string;
  evidence: ScorecardEvidence[];
  gap: string;
  evidence_unverified?: boolean;
}

export interface ScorecardDrill {
  axis: ScorecardAxisId;
  title: string;
  task: string;
  minutes: number;
  success: string;
}

export interface Scorecard {
  status: ScoringStatus;
  axes?: ScorecardAxisItem[];
  overall?: { bar: OverallBar; summary: string };
  overall_score?: number | null;
  drills?: ScorecardDrill[];
  reason?: string;
  error?: string;
  model?: string;
  finished_at?: string;
  thinking_ms?: number | null;
}

export interface DeliveryMetrics {
  duration_s: number;
  target_window: { min_s: number; max_s: number };
  within_window: "under" | "within" | "over";
  total_words: number;
  words_per_minute: number;
  filler_counts: Record<string, number>;
  filler_total: number;
  filler_per_minute: number;
  long_pauses: number | null;
  pauses_measured: boolean;
  pause_positions_ms?: number[];
  lead_in_s?: number | null;
  trailing_s?: number | null;
}

export interface WrittenEvaluation {
  status: ScoringStatus;
  commend_1?: string;
  recommend?: string;
  commend_2?: string;
  summary?: string;
  focus_next?: string;
  evidence_unverified?: boolean;
  reason?: string;
  error?: string;
  model?: string;
  finished_at?: string;
  thinking_ms?: number | null;
}

export interface SaveWorkspaceRequest {
  notes: string;
  diagram: unknown | null;
  diagramPng?: string | null;
}

export interface SessionScores {
  overall: number | null;
  axes: Partial<Record<ScorecardAxisId, number | null>>;
}

export interface SessionListItem {
  id: string;
  mode: SessionMode;
  preset?: ToastmastersPreset;
  title: string;
  when: string;
  dur: string;
  durationSeconds: number;
  status: SessionStatus;
  pill: [PillTone, string];
  stat: string;
  snip: string;
  startedAt?: string;
  endedAt?: string | null;
  turns?: number;
  persona?: string;
  resumable?: boolean;
  scores?: SessionScores;
  isMock?: boolean;
}

export interface RestoreTurn {
  speaker: "user" | "agent";
  text: string;
  status: "final" | "interrupted";
  turnId: number;
  atMs: number;
  playedMs?: number;
}

export interface RestoreInfo {
  topic: string;
  preset?: ToastmastersPreset;
  timingChimes?: boolean;
  drillMinutes?: number;
  activeDurationMs: number;
  turns: RestoreTurn[];
}

export type AudioCompressionStatus = "none" | "pending" | "running" | "done" | "failed";

export type AudioFormat = "opus" | "wav";

export interface SessionAudio {
  recorded: boolean;
  durationSeconds: number;
  compression: AudioCompressionStatus;
  formats: AudioFormat[];
  urls: Partial<Record<AudioFormat, string>>;
}

export interface TurnAudioSpan {
  audioStart?: number;
  audioEnd?: number;
}

export interface SystemDesignTurn extends TurnAudioSpan {
  who: "You" | "Agent";
  at: number;
  kind?: "agent" | "agent cut";
  cut?: number;
  text: string;
  note?: string;
}

export interface ScorecardAxis {
  name: string;
  score: number;
  why: string;
}

export interface SystemDesignDetail {
  mode: "system_design";
  session: SessionListItem;
  dateLabel: string;
  turnCount: number;
  statusPill: [PillTone, string];
  turns: SystemDesignTurn[];
  overallLabel: string;
  overallTone: PillTone;
  overallSummary: string;
  axes: ScorecardAxis[];
  drills: string[];
  notes: string;
  diagramSnapshot: unknown | null;
  hasDiagramPng?: boolean;
  diagramPngUrl?: string | null;
  diagramAnalysis?: DiagramAnalysis;
  scorecard?: Scorecard;
  audio?: SessionAudio;
  restore?: RestoreInfo;
  isMock?: boolean;
}

export type ToastmastersSegment =
  | ["t", string]
  | ["f", string]
  | ["r", string]
  | ["g", number];

export interface ToastmastersTurn extends TurnAudioSpan {
  who: "You" | "Agent";
  at: number;
  kind?: "agent" | "agent cut";
  cut?: number;
  segs: ToastmastersSegment[];
  note?: string;
}

export interface ToastmastersPause {
  atSeconds: number;
  lengthSeconds: number;
  kind: "long" | "hesitation";
}

export interface ToastmastersFillerCount {
  word: string;
  count: number;
}

export interface ToastmastersDetail {
  mode: "toastmasters";
  session: SessionListItem;
  dateLabel: string;
  presetLabel: string;
  preset?: ToastmastersPreset;
  timingChimes?: boolean;
  statusPill: [PillTone, string];
  timingSource: "nemotron_stream" | "vad_degraded";
  speechDurationLabel: string;
  timingSummary: string;
  timingWindowPercent: { left: number; width: number; marker: number };
  timingScaleLabels: Array<{ left: number; text: string }>;
  overallWpm: number;
  articulationWpm: number;
  fillerTotal: number;
  fillerRatePerMin: number;
  longPauseCount: number;
  wpmBuckets: number[];
  paceSummary: string;
  fillers: ToastmastersFillerCount[];
  pauses: ToastmastersPause[];
  turns: ToastmastersTurn[];
  writtenEval: {
    commend1: string;
    recommendations: string[];
    commend2: string;
  };
  turnCount?: number;
  notes?: string;
  diagramSnapshot?: unknown | null;
  hasDiagramPng?: boolean;
  diagramPngUrl?: string | null;
  diagramAnalysis?: DiagramAnalysis;
  metrics?: DeliveryMetrics | null;
  speechEvalDelivered?: boolean;
  writtenEvaluation?: WrittenEvaluation;
  audio?: SessionAudio;
  restore?: RestoreInfo;
  isMock?: boolean;
}

export type SessionDetail = SystemDesignDetail | ToastmastersDetail;

export type TopicSource = "model" | "list";

export type TopicFallbackReason = "live_session" | "warming_up";

export interface GenerateTopicRequest {
  mode: SessionMode;
  preset?: ToastmastersPreset;
  theme?: string;
  suggestion?: string;
}

export interface GenerateTopicResponse {
  topic: string;
  source: TopicSource;
  fallbackReason?: TopicFallbackReason;
}

export interface SuggestTopicsRequest {
  mode: SessionMode;
  preset?: ToastmastersPreset;
  count?: number;
  signal?: AbortSignal;
}

export interface SuggestTopicsResponse {
  topics: string[];
}

export interface CheckTopicRequest {
  mode: SessionMode;
  preset?: ToastmastersPreset;
  topic: string;
}

export interface CheckTopicResponse {
  ok: boolean;
  session_id?: string;
  when?: string;
  matched_title?: string;
  started_at?: string;
}

export type ModelsState = "loaded" | "unloaded" | "loading" | "unloading";

export type ModelsBusyReason = "session_active" | "job_running" | "analysis_running";

export interface ModelsStatus {
  state: ModelsState;
  idle_unload_s: number;
  idle_unload_default_s: number;
  loaded_at: string | null;
  loading_started_at?: string | null;
  last_activity_at: string | null;
  unload_in_s: number | null;
  footprint_gb: number;
  last_error?: string | null;
  busy_reason?: ModelsBusyReason | null;
  load_count?: number;
  unload_count?: number;
}

export class ModelsApiError extends Error {
  readonly code: string;
  readonly status: number;
  readonly availableGb?: number;
  readonly requiredGb?: number;

  constructor(
    code: string,
    message: string,
    status: number,
    details?: { availableGb?: number; requiredGb?: number },
  ) {
    super(message);
    this.name = "ModelsApiError";
    this.code = code;
    this.status = status;
    this.availableGb = details?.availableGb;
    this.requiredGb = details?.requiredGb;
  }
}

export interface SystemHealth {
  lowPowerMode: boolean;
  databaseRunning: boolean;
  modelsReady?: boolean;
  modelsState?: ModelsState;
  busyReason?: ModelsBusyReason | null;
  reason?: string;
  modelsLoaded: string;
  memoryFree: string;
  diskFree: string;
}

export interface ImageReviewRequest {
  sessionId: string;
  question: string;
  useSessionDiagram?: boolean;
  fileName?: string;
}

export interface ImageReviewResponse {
  answer: string;
}

export interface SearchMatchSpan {
  start: number;
  end: number;
}

export interface SearchHit {
  session_id: string;
  title: string;
  mode: SessionMode;
  started_at: string;
  kind: string;
  turn: number;
  speaker: string;
  at_ms: number;
  snippet: string;
  matches: SearchMatchSpan[];
}

export interface SearchResponse {
  hits: SearchHit[];
  sessions: Record<string, SessionListItem>;
}

export interface ImportSessionResult {
  id: string;
  created: boolean;
}

export type ImageReviewStatus = "pending" | "running" | "done" | "failed";

export interface ImageReviewItem {
  id: string;
  filename: string;
  question: string;
  status: ImageReviewStatus;
  text: string | null;
  error: string | null;
  created_at: string;
  finished_at: string | null;
  model: string | null;
  image_url: string;
}

export interface CreateImageReviewRequest {
  file?: File;
  useSessionDiagram?: boolean;
  question?: string;
}

export interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  content: string;
  thinking: string | null;
  thinking_ms: number | null;
  created_at: string;
  truncated: boolean;
}

export type ChatStreamEvent =
  | { type: "thinking"; text: string }
  | { type: "answer"; text: string }
  | {
      type: "done";
      message_id: string;
      thinking_ms: number | null;
      answer_tokens: number;
      truncated: boolean;
      truncated_context?: boolean;
    }
  | { type: "error"; code: string; message: string };

export interface ChatRequestOptions {
  thinking?: boolean;
  signal?: AbortSignal;
}

export class ChatApiError extends Error {
  readonly code: string;
  readonly status: number;

  constructor(code: string, message: string, status: number) {
    super(message);
    this.name = "ChatApiError";
    this.code = code;
    this.status = status;
  }
}

export interface VoiceAgentApi {
  listSessions(mode?: SessionMode, options?: { signal?: AbortSignal }): Promise<SessionListItem[]>;
  getSession(id: string): Promise<SessionDetail | null>;
  deleteSession(id: string): Promise<void>;
  saveWorkspace(id: string, payload: SaveWorkspaceRequest): Promise<void>;
  retryDiagramAnalysis(id: string): Promise<DiagramAnalysis>;
  getSessionAudio?(id: string): Promise<SessionAudio | null>;
  retryScorecard(id: string): Promise<Scorecard>;
  retryWrittenEvaluation(id: string): Promise<WrittenEvaluation>;
  generateTopic(req: GenerateTopicRequest): Promise<GenerateTopicResponse>;
  checkTopic(req: CheckTopicRequest): Promise<CheckTopicResponse>;
  suggestTopics(req: SuggestTopicsRequest): Promise<SuggestTopicsResponse>;
  getHealth(options?: { signal?: AbortSignal }): Promise<SystemHealth>;
  getModelsStatus?(options?: { signal?: AbortSignal }): Promise<ModelsStatus>;
  loadModels?(options?: { force?: boolean }): Promise<ModelsStatus>;
  unloadModels?(): Promise<ModelsStatus>;
  updateModelsSettings?(idleUnloadS: number): Promise<ModelsStatus>;
  reviewImage(req: ImageReviewRequest): Promise<ImageReviewResponse>;
  chatHistory(id: string): Promise<ChatMessage[]>;
  clearChat(id: string): Promise<void>;
  chat(id: string, message: string, options?: ChatRequestOptions): AsyncIterable<ChatStreamEvent>;
  previewPersona?(personaId: PersonaId): Promise<Blob>;
  searchSessions?(
    query: string,
    options?: { mode?: SessionMode; limit?: number; signal?: AbortSignal },
  ): Promise<SearchResponse>;
  exportSessionUrl?(id: string): string;
  importSession?(
    fileOrJson: File | string,
    options?: { asCopy?: boolean },
  ): Promise<ImportSessionResult>;
  listImageReviews?(sessionId: string): Promise<ImageReviewItem[]>;
  createImageReview?(
    sessionId: string,
    req: CreateImageReviewRequest,
  ): Promise<ImageReviewItem>;
  deleteImageReview?(sessionId: string, imageId: string): Promise<void>;
  retryImageReview?(sessionId: string, imageId: string): Promise<ImageReviewItem>;
}

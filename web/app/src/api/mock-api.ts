import type { SessionMode } from "../protocol/messages";
import { MOCK_SESSIONS, buildMockSessionDetail } from "./mock-data";
import {
  checkTopicAgainstSessions,
  generateTopicAgainstSessions,
  suggestTopicsAgainstSessions,
} from "./topics";
import {
  isSessionInProgress,
  type ChatMessage,
  type ChatRequestOptions,
  type ChatStreamEvent,
  type CheckTopicRequest,
  type CheckTopicResponse,
  type DiagramAnalysis,
  type GenerateTopicRequest,
  type GenerateTopicResponse,
  type ImageReviewRequest,
  type ImageReviewResponse,
  type ModelsStatus,
  type SaveWorkspaceRequest,
  type Scorecard,
  type SessionDetail,
  type SessionListItem,
  type SuggestTopicsRequest,
  type SuggestTopicsResponse,
  type SystemHealth,
  type VoiceAgentApi,
  type WrittenEvaluation,
} from "./types";

export interface MockApiOptions {
  delayMs?: number;
  sessions?: SessionListItem[];
  health?: Partial<SystemHealth>;
  random?: () => number;
}

function sleep(ms: number): Promise<void> {
  if (ms <= 0) return Promise.resolve();
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export function createMockApi(options: MockApiOptions = {}): VoiceAgentApi {
  const delayMs = options.delayMs ?? 120;
  const sessions = options.sessions ? [...options.sessions] : [...MOCK_SESSIONS];
  const random = options.random ?? Math.random;
  const workspaces = new Map<string, SaveWorkspaceRequest>();
  const chats = new Map<string, ChatMessage[]>();
  const health: SystemHealth = {
    lowPowerMode: false,
    databaseRunning: true,
    modelsReady: true,
    modelsState: "loaded",
    modelsLoaded: "Loaded, 4 of 4",
    memoryFree: "9.4 GB free",
    diskFree: "312 GB free",
    ...options.health,
  };
  let modelsStatus: ModelsStatus = {
    state: health.modelsState ?? (health.modelsReady === false ? "unloaded" : "loaded"),
    idle_unload_s: 900,
    idle_unload_default_s: 900,
    loaded_at: health.modelsReady === false ? null : new Date().toISOString(),
    loading_started_at: null,
    last_activity_at: new Date().toISOString(),
    unload_in_s: health.modelsReady === false ? null : 900,
    footprint_gb: health.modelsReady === false ? 0 : 21.8,
    last_error: null,
    busy_reason: null,
  };

  return {
    async listSessions(mode?: SessionMode): Promise<SessionListItem[]> {
      await sleep(delayMs);
      if (!mode) return [...sessions];
      return sessions.filter((session) => session.mode === mode);
    },

    async getSession(id: string): Promise<SessionDetail | null> {
      await sleep(delayMs);
      const session = sessions.find((item) => item.id === id);
      if (!session) {
        throw new Error(`Session not found: ${id}`);
      }
      const detail = buildMockSessionDetail(session);
      const saved = workspaces.get(id);
      if (saved && detail.mode === "system_design") {
        detail.notes = saved.notes;
        detail.diagramSnapshot = saved.diagram;
      }
      return detail;
    },

    async deleteSession(id: string): Promise<void> {
      await sleep(delayMs);
      const index = sessions.findIndex((item) => item.id === id);
      if (index === -1) {
        throw new Error(`Session not found: ${id}`);
      }
      if (isSessionInProgress(sessions[index].status)) {
        throw new Error("Cannot delete a session while it is in progress.");
      }
      sessions.splice(index, 1);
      workspaces.delete(id);
      chats.delete(id);
    },

    async saveWorkspace(id: string, payload: SaveWorkspaceRequest): Promise<void> {
      await sleep(delayMs);
      workspaces.set(id, payload);
    },

    async retryDiagramAnalysis(_id: string): Promise<DiagramAnalysis> {
      await sleep(Math.min(delayMs, 40));
      return { status: "pending" };
    },

    async retryScorecard(_id: string): Promise<Scorecard> {
      await sleep(Math.min(delayMs, 40));
      return { status: "pending" };
    },

    async retryWrittenEvaluation(_id: string): Promise<WrittenEvaluation> {
      await sleep(Math.min(delayMs, 40));
      return { status: "pending" };
    },

    async checkTopic(req: CheckTopicRequest): Promise<CheckTopicResponse> {
      await sleep(delayMs);
      return checkTopicAgainstSessions(req, sessions);
    },

    async generateTopic(req: GenerateTopicRequest): Promise<GenerateTopicResponse> {
      await sleep(delayMs);
      return generateTopicAgainstSessions(req, sessions, random);
    },

    async suggestTopics(req: SuggestTopicsRequest): Promise<SuggestTopicsResponse> {
      await sleep(delayMs);
      return suggestTopicsAgainstSessions(req, sessions, random);
    },

    async getHealth(): Promise<SystemHealth> {
      await sleep(Math.min(delayMs, 40));
      return { ...health };
    },

    async getModelsStatus(): Promise<ModelsStatus> {
      await sleep(Math.min(delayMs, 20));
      return { ...modelsStatus };
    },

    async loadModels(): Promise<ModelsStatus> {
      await sleep(Math.min(delayMs, 40));
      modelsStatus = {
        ...modelsStatus,
        state: "loaded",
        loaded_at: new Date().toISOString(),
        loading_started_at: null,
        last_activity_at: new Date().toISOString(),
        unload_in_s: modelsStatus.idle_unload_s > 0 ? modelsStatus.idle_unload_s : null,
        footprint_gb: 21.8,
        last_error: null,
      };
      health.modelsReady = true;
      health.modelsState = "loaded";
      health.modelsLoaded = "Ready";
      return { ...modelsStatus };
    },

    async unloadModels(): Promise<ModelsStatus> {
      await sleep(Math.min(delayMs, 40));
      modelsStatus = {
        ...modelsStatus,
        state: "unloaded",
        loaded_at: null,
        loading_started_at: null,
        unload_in_s: null,
        footprint_gb: 0,
      };
      health.modelsReady = false;
      health.modelsState = "unloaded";
      health.modelsLoaded = "Unloaded";
      return { ...modelsStatus };
    },

    async updateModelsSettings(idleUnloadS: number): Promise<ModelsStatus> {
      await sleep(Math.min(delayMs, 20));
      modelsStatus = {
        ...modelsStatus,
        idle_unload_s: idleUnloadS,
        unload_in_s: modelsStatus.state === "loaded" && idleUnloadS > 0 ? idleUnloadS : null,
      };
      return { ...modelsStatus };
    },

    async reviewImage(req: ImageReviewRequest): Promise<ImageReviewResponse> {
      await sleep(Math.max(delayMs, 150));
      if (req.useSessionDiagram) {
        return {
          answer:
            "Example answer. This is canned text for the mockup.\n\nThe diagram reads left to right and is easy to follow. The arrow into the rate limiter has no label, so say whether the limiter sits inline or beside the gateway, and add what happens to a rejected request.",
        };
      }
      return {
        answer:
          "Example answer. This is canned text for the mockup.\n\nThe diagram shows five boxes, but the arrows between the cache and the database do not say which direction data moves. Add one label per arrow, such as \"read through\" and \"write behind\", and cut the monitoring box, which a two minute explanation will not reach.",
      };
    },

    async chatHistory(id: string): Promise<ChatMessage[]> {
      await sleep(Math.min(delayMs, 30));
      return [...(chats.get(id) ?? [])];
    },

    async clearChat(id: string): Promise<void> {
      await sleep(Math.min(delayMs, 30));
      chats.delete(id);
    },

    async *chat(
      id: string,
      message: string,
      options?: ChatRequestOptions,
    ): AsyncIterable<ChatStreamEvent> {
      const thinkingOn = options?.thinking ?? true;
      const nowIso = new Date().toISOString();
      const thinkingText = "Checking the transcript and notes for specific turns.";
      const answerText = `Mock coach response to: **${message}**\n\n- Cite [turn 1, 00:01]\n- Add concrete numbers`;

      if (thinkingOn) {
        if (options?.signal?.aborted) return;
        await sleep(Math.min(delayMs, 20));
        if (options?.signal?.aborted) return;
        yield { type: "thinking", text: thinkingText };
      }
      if (options?.signal?.aborted) return;
      await sleep(Math.min(delayMs, 20));
      if (options?.signal?.aborted) return;
      yield { type: "answer", text: answerText };

      const msgId = `mock-msg-${Date.now()}`;
      const existing = chats.get(id) ?? [];
      chats.set(id, [
        ...existing,
        {
          id: `mock-u-${Date.now()}`,
          role: "user",
          content: message,
          thinking: null,
          thinking_ms: null,
          created_at: nowIso,
          truncated: false,
        },
        {
          id: msgId,
          role: "assistant",
          content: answerText,
          thinking: thinkingOn ? thinkingText : null,
          thinking_ms: thinkingOn ? 1200 : null,
          created_at: nowIso,
          truncated: false,
        },
      ]);
      yield {
        type: "done",
        message_id: msgId,
        thinking_ms: thinkingOn ? 1200 : null,
        answer_tokens: answerText.split(/\s+/).length,
        truncated: false,
        truncated_context: false,
      };
    },
  };
}

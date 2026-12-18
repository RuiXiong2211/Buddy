import type { VoiceAgentApi } from "../api/types";

export interface WorkspaceData {
  notes: string;
  diagram: unknown | null;
  diagramPng?: string | null;
  updatedAt: number;
}

export interface WorkspaceStore {
  load(sessionId: string): Promise<WorkspaceData | null>;
  save(sessionId: string, data: WorkspaceData): Promise<void>;
}

const KEY_PREFIX = "va-workspace:";

export class LocalStorageWorkspaceStore implements WorkspaceStore {
  async load(sessionId: string): Promise<WorkspaceData | null> {
    try {
      const raw = localStorage.getItem(`${KEY_PREFIX}${sessionId}`);
      if (!raw) return null;
      const parsed = JSON.parse(raw) as Partial<WorkspaceData>;
      return {
        notes: typeof parsed.notes === "string" ? parsed.notes : "",
        diagram: parsed.diagram ?? null,
        updatedAt: typeof parsed.updatedAt === "number" ? parsed.updatedAt : Date.now(),
      };
    } catch {
      return null;
    }
  }

  async save(sessionId: string, data: WorkspaceData): Promise<void> {
    try {
      localStorage.setItem(
        `${KEY_PREFIX}${sessionId}`,
        JSON.stringify({ notes: data.notes, diagram: data.diagram, updatedAt: data.updatedAt }),
      );
    } catch {
      throw new Error("Could not save workspace to local storage");
    }
  }
}

export class ServerWorkspaceStore implements WorkspaceStore {
  private readonly api: VoiceAgentApi;

  constructor(api: VoiceAgentApi) {
    this.api = api;
  }

  async load(sessionId: string): Promise<WorkspaceData | null> {
    try {
      const detail = await this.api.getSession(sessionId);
      if (!detail) return null;
      const notes = detail.notes ?? "";
      const diagram = detail.diagramSnapshot ?? null;
      if (!notes && diagram === null) return null;
      return {
        notes,
        diagram,
        updatedAt: Date.now(),
      };
    } catch {
      return null;
    }
  }

  async save(sessionId: string, data: WorkspaceData): Promise<void> {
    await this.api.saveWorkspace(sessionId, {
      notes: data.notes,
      diagram: data.diagram,
      diagramPng: data.diagramPng,
    });
  }
}

export const defaultWorkspaceStore: WorkspaceStore = new LocalStorageWorkspaceStore();

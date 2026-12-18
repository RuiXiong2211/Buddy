declare module "*devserver/fake-server.mjs" {
  export interface FakeServerAck {
    type: "tts.playback_ack";
    ctrl_seq?: number;
    turn_id: number;
    played_ms: number;
    last_chunk_idx: number | null;
    end_of_turn?: boolean;
  }

  export interface FakeServerHandle {
    state: {
      sockets: Set<unknown>;
      receivedMessages: Array<Record<string, unknown>>;
      receivedAcks: FakeServerAck[];
      receivedAudioFrames: Array<{
        msgType: number;
        flags: number;
        seq: number;
        turnId: number;
        tsMs: number;
        pcm: Uint8Array;
      }>;
      closeCounts: number;
    };
    start: () => Promise<{ host: string; port: number; wsUrl: string }>;
    emitTimerSignal: (signal: string, elapsedMs: number) => void;
    sendStaleAudio: (turnId: number, seq?: number) => void;
    sendWarning: (code: string, message: string) => void;
    sendUnknown: (payload: Record<string, unknown>) => void;
    forceCloseAll: (code?: number, reason?: string) => void;
    stop: () => Promise<void>;
  }

  export function createFakeServer(options?: {
    host?: string;
    port?: number;
  }): FakeServerHandle;
}

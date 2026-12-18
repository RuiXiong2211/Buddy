import type { RestoreInfo } from "../api/types";
import type { TranscriptEntry } from "../protocol/session-client";

export function restoredTranscript(info: RestoreInfo): TranscriptEntry[] {
  return info.turns.map((turn, index) => ({
    id: `restored-${index + 1}`,
    turnId: turn.turnId,
    speaker: turn.speaker,
    status: turn.status,
    text: turn.text,
    sessionStartMs: turn.atMs,
    ...(turn.playedMs !== undefined ? { playedMs: turn.playedMs } : {}),
  }));
}

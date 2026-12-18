import type { DecodedAudioFrame } from "../protocol/codec";
import { PLAYBACK_JITTER_MS, PLAYBACK_SAMPLE_RATE } from "../protocol/messages";

export interface PlaybackAckResult {
  turnId: number;
  playedMs: number;
  lastChunkIdx: number | null;
}

export interface PlaybackTrackerOptions {
  nowMs?: () => number;
  jitterBufferMs?: number;
  defaultSampleRate?: number;
}

export function pcmDurationMs(byteLength: number, sampleRate = PLAYBACK_SAMPLE_RATE): number {
  if (byteLength <= 0 || sampleRate <= 0) return 0;
  return (byteLength / 2 / sampleRate) * 1000;
}

export class PlaybackTracker {
  private readonly nowMs: () => number;
  private readonly jitterBufferMs: number;
  private readonly defaultSampleRate: number;

  private activeTurnId: number | null = null;
  private minAcceptedTurnId = 0;
  private readonly stoppedTurns = new Set<number>();

  private turnStartMs: number | null = null;
  private queuedMs = 0;
  private lastChunkIdx: number | null = null;
  private eotReceived = false;
  private eotChunkIdx: number | null = null;
  private completed = false;

  constructor(options: PlaybackTrackerOptions = {}) {
    this.nowMs = options.nowMs ?? (() => performance.now());
    this.jitterBufferMs = options.jitterBufferMs ?? PLAYBACK_JITTER_MS;
    this.defaultSampleRate = options.defaultSampleRate ?? PLAYBACK_SAMPLE_RATE;
  }

  get currentTurnId(): number | null {
    return this.activeTurnId;
  }

  get isPrebuffering(): boolean {
    return this.activeTurnId !== null && this.turnStartMs === null;
  }

  get totalQueuedMs(): number {
    return Math.round(this.queuedMs);
  }

  isStale(turnId: number): boolean {
    return turnId < this.minAcceptedTurnId || this.stoppedTurns.has(turnId);
  }

  enqueue(frame: DecodedAudioFrame): boolean {
    if (this.isStale(frame.turnId)) return false;

    if (this.activeTurnId !== frame.turnId) {
      if (this.activeTurnId !== null && frame.turnId < this.activeTurnId) {
        return false;
      }
      this.resetTurn(frame.turnId);
    }

    if (frame.pcm.byteLength > 0) {
      const rate = frame.sampleRate || this.defaultSampleRate;
      this.queuedMs += pcmDurationMs(frame.pcm.byteLength, rate);
      this.lastChunkIdx = frame.seq;
    }

    if (frame.endOfTurn) {
      this.eotReceived = true;
      this.eotChunkIdx = frame.seq;
      if (this.lastChunkIdx === null) {
        this.lastChunkIdx = frame.seq;
      }
      if (this.turnStartMs === null) {
        this.turnStartMs = this.nowMs();
      }
    } else if (this.turnStartMs === null && this.queuedMs >= this.jitterBufferMs) {
      this.turnStartMs = this.nowMs();
    }

    return true;
  }

  getPlayedMs(turnId?: number): number {
    if (this.activeTurnId === null) return 0;
    if (turnId !== undefined && turnId !== this.activeTurnId) return 0;
    if (this.turnStartMs === null) return 0;
    const elapsed = Math.max(0, this.nowMs() - this.turnStartMs);
    return Math.min(Math.round(this.queuedMs), Math.round(elapsed));
  }

  remainingMs(): number {
    if (this.activeTurnId === null || this.completed) return 0;
    if (this.turnStartMs === null) return Math.round(this.queuedMs);
    return Math.max(0, Math.round(this.queuedMs) - this.getPlayedMs());
  }

  pollCompletion(): PlaybackAckResult | null {
    if (this.activeTurnId === null || !this.eotReceived || this.completed) {
      return null;
    }
    const targetMs = Math.round(this.queuedMs);
    const playedMs = this.getPlayedMs();
    if (playedMs < targetMs) return null;

    const result: PlaybackAckResult = {
      turnId: this.activeTurnId,
      playedMs: targetMs,
      lastChunkIdx: this.lastChunkIdx ?? this.eotChunkIdx,
    };
    this.completed = true;
    this.minAcceptedTurnId = Math.max(this.minAcceptedTurnId, this.activeTurnId + 1);
    this.activeTurnId = null;
    return result;
  }

  stop(turnId: number): PlaybackAckResult {
    this.stoppedTurns.add(turnId);
    this.minAcceptedTurnId = Math.max(this.minAcceptedTurnId, turnId + 1);

    if (this.activeTurnId !== turnId) {
      return { turnId, playedMs: 0, lastChunkIdx: null };
    }

    const playedMs = this.getPlayedMs(turnId);
    const lastChunkIdx = this.lastChunkIdx;
    this.clearActive();
    return { turnId, playedMs, lastChunkIdx };
  }

  resetAll(): void {
    this.clearActive();
    this.stoppedTurns.clear();
    this.minAcceptedTurnId = 0;
  }

  private resetTurn(turnId: number): void {
    this.activeTurnId = turnId;
    this.minAcceptedTurnId = Math.max(this.minAcceptedTurnId, turnId);
    this.turnStartMs = null;
    this.queuedMs = 0;
    this.lastChunkIdx = null;
    this.eotReceived = false;
    this.eotChunkIdx = null;
    this.completed = false;
  }

  private clearActive(): void {
    this.activeTurnId = null;
    this.turnStartMs = null;
    this.queuedMs = 0;
    this.lastChunkIdx = null;
    this.eotReceived = false;
    this.eotChunkIdx = null;
    this.completed = false;
  }
}

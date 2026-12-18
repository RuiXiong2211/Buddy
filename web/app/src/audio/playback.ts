import type { DecodedAudioFrame } from "../protocol/codec";
import { PLAYBACK_JITTER_MS, PLAYBACK_SAMPLE_RATE } from "../protocol/messages";
import { PlaybackTracker, type PlaybackAckResult } from "./playback-tracker";

export type PlaybackOutputMode = "idle" | "initializing" | "worklet" | "fallback";

export interface PlaybackOutput {
  prepare?: () => void;
  enqueueFrame: (frame: DecodedAudioFrame) => boolean;
  stop: (turnId: number) => PlaybackAckResult;
  setOnTurnComplete: (callback: ((result: PlaybackAckResult) => void) | null) => void;
  close: () => Promise<void>;
}

export interface AudioPlaybackOptions {
  nowMs?: () => number;
  jitterBufferMs?: number;
  enableWebAudio?: boolean;
  workletUrl?: string;
}

function pcmBytesToInt16(bytes: Uint8Array): Int16Array {
  const sampleCount = Math.floor(bytes.byteLength / 2);
  const out = new Int16Array(sampleCount);
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  for (let i = 0; i < sampleCount; i++) {
    out[i] = view.getInt16(i * 2, true);
  }
  return out;
}

export class AudioPlaybackController implements PlaybackOutput {
  private readonly tracker: PlaybackTracker;
  private readonly enableWebAudio: boolean;
  private readonly workletUrl?: string;

  private onTurnComplete: ((result: PlaybackAckResult) => void) | null = null;
  private completionTimer: ReturnType<typeof setTimeout> | null = null;

  private ctx: AudioContext | null = null;
  private workletNode: AudioWorkletNode | null = null;
  private outputMode: PlaybackOutputMode = "idle";
  private pendingFrames: DecodedAudioFrame[] = [];
  private initGeneration = 0;
  private activeSources = new Set<AudioBufferSourceNode>();
  private nextBufferTime = 0;

  constructor(options: AudioPlaybackOptions = {}) {
    this.tracker = new PlaybackTracker({
      nowMs: options.nowMs,
      jitterBufferMs: options.jitterBufferMs ?? PLAYBACK_JITTER_MS,
    });
    this.enableWebAudio = options.enableWebAudio ?? typeof AudioContext !== "undefined";
    this.workletUrl = options.workletUrl;
  }

  get mode(): PlaybackOutputMode {
    return this.outputMode;
  }

  setOnTurnComplete(callback: ((result: PlaybackAckResult) => void) | null): void {
    this.onTurnComplete = callback;
  }

  prepare(): void {
    if (!this.enableWebAudio) return;
    this.ensureAudioReady();
  }

  enqueueFrame(frame: DecodedAudioFrame): boolean {
    const accepted = this.tracker.enqueue(frame);
    if (!accepted) return false;

    if (this.enableWebAudio) {
      if (this.outputMode === "idle") {
        this.ensureAudioReady();
      }
      if (this.ctx && this.ctx.state === "suspended") {
        void this.ctx.resume().catch(() => undefined);
      }
      if (this.outputMode === "initializing") {
        this.pendingFrames.push(frame);
      } else {
        this.forwardToAudio(frame);
      }
    }

    if (frame.endOfTurn) {
      this.scheduleCompletionCheck();
    }
    return true;
  }

  stop(turnId: number): PlaybackAckResult {
    this.clearCompletionTimer();
    const result = this.tracker.stop(turnId);
    this.pendingFrames = this.pendingFrames.filter(
      (frame) => frame.turnId !== turnId && !this.tracker.isStale(frame.turnId),
    );

    if (this.outputMode === "worklet" && this.workletNode) {
      this.workletNode.port.postMessage({ type: "flush", turnId });
    }
    this.stopActiveSources();

    return result;
  }

  async close(): Promise<void> {
    this.initGeneration += 1;
    this.clearCompletionTimer();
    this.tracker.resetAll();
    this.pendingFrames = [];
    this.stopActiveSources();
    this.workletNode?.disconnect();
    this.workletNode = null;
    this.outputMode = "idle";
    if (this.ctx) {
      const ctx = this.ctx;
      this.ctx = null;
      await ctx.close();
    }
  }

  private ensureAudioReady(): void {
    if (this.outputMode !== "idle" || typeof AudioContext === "undefined") return;
    this.outputMode = "initializing";
    const generation = ++this.initGeneration;
    void this.initWebAudio(generation);
  }

  private async initWebAudio(generation: number): Promise<void> {
    let ctx: AudioContext;
    try {
      ctx = new AudioContext();
    } catch {
      if (this.initGeneration === generation) {
        this.outputMode = "idle";
        this.pendingFrames = [];
      }
      return;
    }

    if (this.initGeneration !== generation) {
      void ctx.close().catch(() => undefined);
      return;
    }
    this.ctx = ctx;

    if (ctx.state === "suspended") {
      await ctx.resume().catch(() => undefined);
    }
    if (this.initGeneration !== generation || this.ctx !== ctx) return;

    if (!ctx.audioWorklet) {
      this.outputMode = "fallback";
      this.drainPendingFrames();
      return;
    }

    try {
      const url =
        this.workletUrl ?? new URL("./worklets/playback-worklet.js", window.location.href).href;
      await ctx.audioWorklet.addModule(url);
      if (this.initGeneration !== generation || this.ctx !== ctx) return;
      const node = new AudioWorkletNode(ctx, "voice-playback");
      node.connect(ctx.destination);
      this.workletNode = node;
      this.outputMode = "worklet";
      this.drainPendingFrames();
    } catch {
      if (this.initGeneration !== generation || this.ctx !== ctx) return;
      this.outputMode = "fallback";
      this.drainPendingFrames();
    }
  }

  private drainPendingFrames(): void {
    const queued = this.pendingFrames;
    this.pendingFrames = [];
    for (const frame of queued) {
      if (this.tracker.isStale(frame.turnId)) continue;
      this.forwardToAudio(frame);
    }
  }

  private forwardToAudio(frame: DecodedAudioFrame): void {
    if (this.outputMode === "worklet") {
      this.sendToWorklet(frame);
      return;
    }
    if (this.outputMode === "fallback") {
      this.sendToFallback(frame);
    }
  }

  private sendToWorklet(frame: DecodedAudioFrame): void {
    if (!this.workletNode) return;
    const samples = pcmBytesToInt16(frame.pcm);
    this.workletNode.port.postMessage(
      {
        type: "enqueue",
        turnId: frame.turnId,
        chunkIdx: frame.seq,
        samples,
        endOfTurn: frame.endOfTurn,
      },
      [samples.buffer],
    );
  }

  private sendToFallback(frame: DecodedAudioFrame): void {
    if (!this.ctx) return;
    const samples = pcmBytesToInt16(frame.pcm);
    if (samples.length === 0) return;
    const rate = frame.sampleRate || PLAYBACK_SAMPLE_RATE;
    const buffer = this.ctx.createBuffer(1, samples.length, rate);
    const channel = buffer.getChannelData(0);
    for (let i = 0; i < samples.length; i++) {
      channel[i] = samples[i] / 0x8000;
    }
    const source = this.ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this.ctx.destination);
    const minStart = this.ctx.currentTime + PLAYBACK_JITTER_MS / 1000;
    const startAt = Math.max(minStart, this.nextBufferTime);
    this.nextBufferTime = startAt + buffer.duration;
    this.activeSources.add(source);
    source.onended = () => {
      this.activeSources.delete(source);
    };
    source.start(startAt);
  }

  private stopActiveSources(): void {
    for (const source of this.activeSources) {
      try {
        source.stop();
      } catch {
        continue;
      }
    }
    this.activeSources.clear();
    this.nextBufferTime = 0;
  }

  private scheduleCompletionCheck(): void {
    this.clearCompletionTimer();
    const done = this.tracker.pollCompletion();
    if (done) {
      this.onTurnComplete?.(done);
      return;
    }
    const waitMs = Math.max(1, this.tracker.remainingMs());
    this.completionTimer = setTimeout(() => {
      this.completionTimer = null;
      this.scheduleCompletionCheck();
    }, waitMs);
  }

  private clearCompletionTimer(): void {
    if (this.completionTimer !== null) {
      clearTimeout(this.completionTimer);
      this.completionTimer = null;
    }
  }
}

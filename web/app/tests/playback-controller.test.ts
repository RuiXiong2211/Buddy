import { afterEach, describe, expect, it, vi } from "vitest";
import { startMicCapture } from "../src/audio/capture";
import { AudioPlaybackController } from "../src/audio/playback";
import {
  FLAG_24KHZ,
  FLAG_END_OF_TURN,
  MSG_AUDIO_DOWN,
  type DecodedAudioFrame,
} from "../src/protocol/codec";

interface WorkletEnqueueMsg {
  type: "enqueue";
  turnId: number;
  chunkIdx: number;
  samples: Int16Array;
  endOfTurn: boolean;
}

interface WorkletFlushMsg {
  type: "flush";
  turnId: number;
}

type WorkletMsg = WorkletEnqueueMsg | WorkletFlushMsg;

interface ScheduledSource {
  startAt: number;
  duration: number;
  stopped: boolean;
}

function makeDownFrame(
  turnId: number,
  seq: number,
  durationMs: number,
  endOfTurn = false,
): DecodedAudioFrame {
  const sampleCount = Math.round((24000 * durationMs) / 1000);
  const pcm = new Uint8Array(sampleCount * 2);
  const view = new DataView(pcm.buffer);
  for (let i = 0; i < sampleCount; i++) {
    view.setInt16(i * 2, (seq + 1) * 10, true);
  }
  return {
    msgType: MSG_AUDIO_DOWN,
    flags: FLAG_24KHZ | (endOfTurn ? FLAG_END_OF_TURN : 0),
    seq,
    turnId,
    tsMs: seq * durationMs,
    pcm,
    sampleRate: 24000,
    endOfTurn,
  };
}

function installFakeWebAudio(options: { hasWorklet?: boolean } = {}) {
  const hasWorklet = options.hasWorklet ?? true;
  const scheduledSources: ScheduledSource[] = [];
  const workletMessages: WorkletMsg[] = [];
  let addModuleCalls = 0;
  let resolveAddModule!: () => void;
  let rejectAddModule!: (err: Error) => void;
  const addModulePromise = new Promise<void>((resolve, reject) => {
    resolveAddModule = resolve;
    rejectAddModule = reject;
  });

  class FakeAudioBuffer {
    readonly duration: number;
    private readonly data: Float32Array;
    constructor(_channels: number, length: number, sampleRate: number) {
      this.duration = length / sampleRate;
      this.data = new Float32Array(length);
    }
    getChannelData(): Float32Array {
      return this.data;
    }
  }

  class FakeBufferSource {
    buffer: FakeAudioBuffer | null = null;
    onended: (() => void) | null = null;
    private record: ScheduledSource | null = null;
    connect() {
      return this;
    }
    start(when = 0) {
      this.record = {
        startAt: when,
        duration: this.buffer?.duration ?? 0,
        stopped: false,
      };
      scheduledSources.push(this.record);
    }
    stop() {
      if (this.record) this.record.stopped = true;
    }
  }

  class FakeAudioContext {
    state: AudioContextState = "running";
    currentTime = 0;
    destination = {};
    audioWorklet = hasWorklet
      ? {
          addModule: () => {
            addModuleCalls += 1;
            return addModulePromise;
          },
        }
      : undefined;
    resume() {
      this.state = "running";
      return Promise.resolve();
    }
    createBuffer(channels: number, length: number, sampleRate: number) {
      return new FakeAudioBuffer(channels, length, sampleRate);
    }
    createBufferSource() {
      return new FakeBufferSource();
    }
    close() {
      this.state = "closed";
      return Promise.resolve();
    }
  }

  class FakeAudioWorkletNode {
    port = {
      postMessage: (msg: WorkletMsg) => {
        workletMessages.push(msg);
      },
    };
    connect() {
      return this;
    }
    disconnect() {
      return undefined;
    }
  }

  const g = globalThis as unknown as Record<string, unknown>;
  const origAudioContext = g.AudioContext;
  const origAudioWorkletNode = g.AudioWorkletNode;
  g.AudioContext = FakeAudioContext;
  g.AudioWorkletNode = FakeAudioWorkletNode;

  return {
    scheduledSources,
    workletMessages,
    getAddModuleCalls: () => addModuleCalls,
    resolveAddModule: async () => {
      resolveAddModule();
      await Promise.resolve();
      await Promise.resolve();
    },
    rejectAddModule: async (err = new Error("worklet load failed")) => {
      rejectAddModule(err);
      await Promise.resolve();
      await Promise.resolve();
    },
    restore: () => {
      g.AudioContext = origAudioContext;
      g.AudioWorkletNode = origAudioWorkletNode;
    },
  };
}

let restoreAudio: (() => void) | null = null;

afterEach(() => {
  restoreAudio?.();
  restoreAudio = null;
});

describe("AudioPlaybackController output state machine", () => {
  it("buffers frames while addModule is pending and drains 100 chunks strictly to worklet in order", async () => {
    const fake = installFakeWebAudio();
    restoreAudio = fake.restore;
    const ctrl = new AudioPlaybackController({ enableWebAudio: true });

    for (let seq = 0; seq < 50; seq++) {
      expect(ctrl.enqueueFrame(makeDownFrame(1, seq, 40))).toBe(true);
    }
    expect(ctrl.mode).toBe("initializing");
    expect(fake.scheduledSources).toHaveLength(0);
    expect(fake.workletMessages).toHaveLength(0);

    await fake.resolveAddModule();
    expect(ctrl.mode).toBe("worklet");
    expect(fake.scheduledSources).toHaveLength(0);

    for (let seq = 50; seq < 100; seq++) {
      expect(ctrl.enqueueFrame(makeDownFrame(1, seq, 40))).toBe(true);
    }
    expect(ctrl.enqueueFrame(makeDownFrame(1, 100, 0, true))).toBe(true);

    expect(fake.scheduledSources).toHaveLength(0);
    const enqueues = fake.workletMessages.filter(
      (m): m is WorkletEnqueueMsg => m.type === "enqueue",
    );
    expect(enqueues).toHaveLength(101);
    expect(enqueues.map((m) => m.chunkIdx)).toEqual(Array.from({ length: 101 }, (_, i) => i));
    expect(enqueues[100].endOfTurn).toBe(true);

    await ctrl.close();
  });

  it("routes all 100 chunks solely to AudioBufferSourceNode back-to-back when addModule rejects", async () => {
    const fake = installFakeWebAudio();
    restoreAudio = fake.restore;
    const ctrl = new AudioPlaybackController({ enableWebAudio: true });

    for (let seq = 0; seq < 50; seq++) {
      ctrl.enqueueFrame(makeDownFrame(1, seq, 40));
    }
    expect(fake.scheduledSources).toHaveLength(0);

    await fake.rejectAddModule();
    expect(ctrl.mode).toBe("fallback");

    for (let seq = 50; seq < 100; seq++) {
      ctrl.enqueueFrame(makeDownFrame(1, seq, 40));
    }
    ctrl.enqueueFrame(makeDownFrame(1, 100, 0, true));

    expect(fake.workletMessages).toHaveLength(0);
    expect(fake.scheduledSources).toHaveLength(100);
    for (let i = 1; i < fake.scheduledSources.length; i++) {
      const prev = fake.scheduledSources[i - 1];
      const curr = fake.scheduledSources[i];
      expect(Math.abs(curr.startAt - (prev.startAt + prev.duration))).toBeLessThan(1e-9);
    }

    await ctrl.close();
  });

  it("discards buffered frames when stop(turnId) is called while initializing", async () => {
    const fake = installFakeWebAudio();
    restoreAudio = fake.restore;
    const ctrl = new AudioPlaybackController({ enableWebAudio: true });

    for (let seq = 0; seq < 20; seq++) {
      ctrl.enqueueFrame(makeDownFrame(1, seq, 40));
    }
    ctrl.stop(1);

    await fake.resolveAddModule();
    expect(ctrl.mode).toBe("worklet");
    expect(fake.scheduledSources).toHaveLength(0);
    expect(fake.workletMessages).toHaveLength(0);

    await ctrl.close();
  });

  it("handles prepare() and a normal second turn cleanly without fallback overlap", async () => {
    const fake = installFakeWebAudio();
    restoreAudio = fake.restore;
    const ctrl = new AudioPlaybackController({ enableWebAudio: true });

    ctrl.prepare();
    expect(fake.getAddModuleCalls()).toBe(1);
    await fake.resolveAddModule();
    expect(ctrl.mode).toBe("worklet");

    for (let seq = 0; seq < 5; seq++) {
      ctrl.enqueueFrame(makeDownFrame(1, seq, 40));
    }
    ctrl.enqueueFrame(makeDownFrame(1, 5, 0, true));

    for (let seq = 0; seq < 5; seq++) {
      expect(ctrl.enqueueFrame(makeDownFrame(2, seq, 40))).toBe(true);
    }
    expect(ctrl.enqueueFrame(makeDownFrame(2, 5, 0, true))).toBe(true);

    expect(fake.scheduledSources).toHaveLength(0);
    const turn2 = fake.workletMessages.filter(
      (m): m is WorkletEnqueueMsg => m.type === "enqueue" && m.turnId === 2,
    );
    expect(turn2).toHaveLength(6);
    expect(turn2.map((m) => m.chunkIdx)).toEqual([0, 1, 2, 3, 4, 5]);

    await ctrl.close();
  });

  it("cleans up mic stream tracks and AudioContext if capture addModule rejects", async () => {
    const stopTrack = vi.fn();
    const closeCtx = vi.fn(async () => undefined);
    const fakeStream = {
      getAudioTracks: () => [{ label: "Test Mic", stop: stopTrack, onended: null }],
      getTracks: () => [{ stop: stopTrack }],
    } as unknown as MediaStream;

    const origMediaDevices = navigator.mediaDevices;
    Object.defineProperty(navigator, "mediaDevices", {
      configurable: true,
      value: {
        getUserMedia: vi.fn(async () => fakeStream),
      },
    });

    const g = globalThis as unknown as Record<string, unknown>;
    const origAudioContext = g.AudioContext;
    class FailingCaptureAudioContext {
      state: AudioContextState = "running";
      sampleRate = 48000;
      destination = {};
      audioWorklet = {
        addModule: () => Promise.reject(new Error("capture worklet failed")),
      };
      createMediaStreamSource() {
        return { connect: () => this, disconnect: () => undefined };
      }
      createGain() {
        return { gain: { value: 0 }, connect: () => this, disconnect: () => undefined };
      }
      close = closeCtx;
    }
    g.AudioContext = FailingCaptureAudioContext;

    try {
      await expect(
        startMicCapture({
          onFrame: () => undefined,
        }),
      ).rejects.toThrow("capture worklet failed");
      expect(stopTrack).toHaveBeenCalledTimes(1);
      expect(closeCtx).toHaveBeenCalledTimes(1);
    } finally {
      g.AudioContext = origAudioContext;
      Object.defineProperty(navigator, "mediaDevices", {
        configurable: true,
        value: origMediaDevices,
      });
    }
  });
});

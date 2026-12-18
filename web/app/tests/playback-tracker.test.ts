import { describe, expect, it } from "vitest";
import { FLAG_24KHZ, FLAG_END_OF_TURN, MSG_AUDIO_DOWN, type DecodedAudioFrame } from "../src/protocol/codec";
import { PlaybackTracker, pcmDurationMs } from "../src/audio/playback-tracker";
import { PcmFrameChunker, computeRmsLevel, downsampleLinear } from "../src/audio/resampler";

function makeDownFrame(
  turnId: number,
  seq: number,
  durationMs: number,
  endOfTurn = false,
): DecodedAudioFrame {
  const sampleCount = Math.round((24000 * durationMs) / 1000);
  const pcm = new Uint8Array(sampleCount * 2);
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

describe("PlaybackTracker with fake clock", () => {
  it("prebuffers until jitter threshold then tracks played_ms accurately", () => {
    let now = 1000;
    const tracker = new PlaybackTracker({ nowMs: () => now, jitterBufferMs: 40 });

    expect(tracker.enqueue(makeDownFrame(1, 0, 20))).toBe(true);
    expect(tracker.isPrebuffering).toBe(true);
    expect(tracker.getPlayedMs(1)).toBe(0);

    now = 1010;
    expect(tracker.enqueue(makeDownFrame(1, 1, 20))).toBe(true);
    expect(tracker.isPrebuffering).toBe(false);
    expect(tracker.getPlayedMs(1)).toBe(0);

    expect(tracker.enqueue(makeDownFrame(1, 2, 160))).toBe(true);
    now = 1135;
    expect(tracker.getPlayedMs(1)).toBe(125);

    now = 2000;
    expect(tracker.getPlayedMs(1)).toBe(200);
  });

  it("reports real played_ms on stop and drops stale frames for that turn", () => {
    let now = 500;
    const tracker = new PlaybackTracker({ nowMs: () => now, jitterBufferMs: 40 });

    tracker.enqueue(makeDownFrame(2, 0, 40));
    tracker.enqueue(makeDownFrame(2, 1, 80));
    tracker.enqueue(makeDownFrame(2, 2, 80));

    now = 595;
    const ack = tracker.stop(2);
    expect(ack).toEqual({ turnId: 2, playedMs: 95, lastChunkIdx: 2 });

    expect(tracker.enqueue(makeDownFrame(2, 3, 40))).toBe(false);
    expect(tracker.enqueue(makeDownFrame(1, 0, 40))).toBe(false);
    expect(tracker.enqueue(makeDownFrame(3, 0, 40))).toBe(true);
  });

  it("completes end-of-turn when playback reaches end of queued audio", () => {
    let now = 200;
    const tracker = new PlaybackTracker({ nowMs: () => now, jitterBufferMs: 40 });

    tracker.enqueue(makeDownFrame(1, 0, 40));
    tracker.enqueue(makeDownFrame(1, 1, 40));
    tracker.enqueue(makeDownFrame(1, 2, 0, true));

    now = 250;
    expect(tracker.pollCompletion()).toBeNull();

    now = 280;
    expect(tracker.pollCompletion()).toEqual({ turnId: 1, playedMs: 80, lastChunkIdx: 1 });
    expect(tracker.pollCompletion()).toBeNull();
  });

  it("computes pcm duration and resamples 48 kHz float audio into 20 ms 16 kHz frames", () => {
    expect(pcmDurationMs(1920, 24000)).toBe(40);
    const input48k = new Float32Array(960);
    input48k.fill(0.5);
    const down16k = downsampleLinear(input48k, 48000, 16000);
    expect(down16k.length).toBe(320);

    const chunker = new PcmFrameChunker(320);
    const frames = chunker.pushFloat(input48k, 48000);
    expect(frames).toHaveLength(1);
    expect(frames[0].length).toBe(320);
    expect(computeRmsLevel(frames[0])).toBeGreaterThan(0.45);
  });
});

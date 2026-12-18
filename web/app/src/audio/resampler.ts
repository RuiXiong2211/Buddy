import { floatToInt16 } from "../../../lib/pcm.js";
import { CAPTURE_FRAME_SAMPLES, CAPTURE_SAMPLE_RATE } from "../protocol/messages";

export function downsampleLinear(
  input: Float32Array,
  sourceRate: number,
  targetRate = CAPTURE_SAMPLE_RATE,
): Float32Array {
  if (input.length === 0 || sourceRate <= 0 || targetRate <= 0) {
    return new Float32Array(0);
  }
  if (sourceRate === targetRate) {
    return input.slice();
  }
  const ratio = sourceRate / targetRate;
  const outLength = Math.floor(input.length / ratio);
  const output = new Float32Array(outLength);
  for (let i = 0; i < outLength; i++) {
    const srcPos = i * ratio;
    const idx = Math.floor(srcPos);
    const frac = srcPos - idx;
    const a = input[idx];
    const b = idx + 1 < input.length ? input[idx + 1] : a;
    output[i] = a + (b - a) * frac;
  }
  return output;
}

export function computeRmsLevel(samples: Int16Array | Float32Array): number {
  if (samples.length === 0) return 0;
  let sumSq = 0;
  const scale = samples instanceof Int16Array ? 1 / 0x8000 : 1;
  for (let i = 0; i < samples.length; i++) {
    const val = samples[i] * scale;
    sumSq += val * val;
  }
  return Math.min(1, Math.sqrt(sumSq / samples.length));
}

export class PcmFrameChunker {
  private readonly frameSamples: number;
  private buffer: Int16Array;
  private filled = 0;

  constructor(frameSamples = CAPTURE_FRAME_SAMPLES) {
    this.frameSamples = frameSamples;
    this.buffer = new Int16Array(frameSamples);
  }

  pushFloat(samples: Float32Array, sourceRate: number): Int16Array[] {
    const resampled = downsampleLinear(samples, sourceRate, CAPTURE_SAMPLE_RATE);
    return this.pushInt16(floatToInt16(resampled));
  }

  pushInt16(samples: Int16Array): Int16Array[] {
    const frames: Int16Array[] = [];
    let offset = 0;
    while (offset < samples.length) {
      const take = Math.min(this.frameSamples - this.filled, samples.length - offset);
      this.buffer.set(samples.subarray(offset, offset + take), this.filled);
      this.filled += take;
      offset += take;
      if (this.filled === this.frameSamples) {
        frames.push(this.buffer.slice());
        this.filled = 0;
      }
    }
    return frames;
  }

  reset(): void {
    this.filled = 0;
  }
}

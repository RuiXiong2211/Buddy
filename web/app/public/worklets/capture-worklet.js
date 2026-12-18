const TARGET_RATE = 16000;
const FRAME_SAMPLES = 320;

class VoiceCaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / TARGET_RATE;
    this.phase = 0;
    this.prevSample = 0;
    this.hasPrev = false;
    this.frame = new Int16Array(FRAME_SAMPLES);
    this.filled = 0;
    this.paused = false;
    this.port.onmessage = (event) => {
      if (event.data && event.data.type === "pause") {
        this.paused = Boolean(event.data.paused);
      }
    };
  }

  pushOutput(sample) {
    const clamped = Math.max(-1, Math.min(1, sample));
    this.frame[this.filled] = clamped < 0 ? Math.round(clamped * 0x8000) : Math.round(clamped * 0x7fff);
    this.filled += 1;
    if (this.filled < FRAME_SAMPLES) return;
    const out = this.frame.slice();
    let sumSq = 0;
    for (let i = 0; i < out.length; i++) {
      const norm = out[i] / 0x8000;
      sumSq += norm * norm;
    }
    const level = Math.sqrt(sumSq / out.length);
    this.filled = 0;
    this.port.postMessage({ type: "frame", samples: out, level }, [out.buffer]);
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input[0] || this.paused) return true;
    const channel = input[0];
    if (this.ratio === 1) {
      for (let i = 0; i < channel.length; i++) {
        this.pushOutput(channel[i]);
      }
      return true;
    }
    let pos = this.phase;
    while (pos < channel.length) {
      const idx = Math.floor(pos);
      const frac = pos - idx;
      const a = idx < 0 ? this.prevSample : channel[idx];
      const b = idx + 1 < channel.length ? channel[idx + 1] : a;
      this.pushOutput(a + (b - a) * frac);
      pos += this.ratio;
    }
    this.prevSample = channel[channel.length - 1];
    this.hasPrev = true;
    this.phase = pos - channel.length;
    return true;
  }
}

registerProcessor("voice-capture", VoiceCaptureProcessor);

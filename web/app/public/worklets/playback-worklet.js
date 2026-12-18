const SOURCE_RATE = 24000;
const JITTER_SAMPLES = 960;
const RING_CAPACITY = SOURCE_RATE * 300;

class VoicePlaybackProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ring = new Float32Array(RING_CAPACITY);
    this.readPos = 0;
    this.writePos = 0;
    this.available = 0;
    this.step = SOURCE_RATE / sampleRate;
    this.frac = 0;
    this.activeTurnId = null;
    this.playedSourceSamples = 0;
    this.lastChunkIdx = null;
    this.eotPending = false;
    this.prebuffering = true;

    this.port.onmessage = (event) => {
      const msg = event.data;
      if (!msg) return;
      if (msg.type === "enqueue") {
        this.handleEnqueue(msg);
      } else if (msg.type === "flush") {
        this.handleFlush(msg.turnId);
      }
    };
  }

  resetQueue() {
    this.readPos = 0;
    this.writePos = 0;
    this.available = 0;
    this.frac = 0;
    this.playedSourceSamples = 0;
    this.lastChunkIdx = null;
    this.eotPending = false;
    this.prebuffering = true;
  }

  handleEnqueue(msg) {
    if (this.activeTurnId !== msg.turnId) {
      this.resetQueue();
      this.activeTurnId = msg.turnId;
    }
    if (msg.samples && msg.samples.length > 0) {
      const samples = msg.samples;
      for (let i = 0; i < samples.length; i++) {
        if (this.available >= RING_CAPACITY) {
          this.readPos = (this.readPos + 1) % RING_CAPACITY;
          this.available -= 1;
        }
        this.ring[this.writePos] = samples[i] / 0x8000;
        this.writePos = (this.writePos + 1) % RING_CAPACITY;
        this.available += 1;
      }
      this.lastChunkIdx = msg.chunkIdx;
    }
    if (msg.endOfTurn) {
      this.eotPending = true;
      this.prebuffering = false;
      if (this.lastChunkIdx === null) {
        this.lastChunkIdx = msg.chunkIdx;
      }
    }
    if (this.available >= JITTER_SAMPLES) {
      this.prebuffering = false;
    }
  }

  handleFlush(turnId) {
    const matches = turnId === undefined || turnId === this.activeTurnId;
    const playedMs = matches ? Math.round((this.playedSourceSamples * 1000) / SOURCE_RATE) : 0;
    const lastChunkIdx = matches ? this.lastChunkIdx : null;
    this.resetQueue();
    this.activeTurnId = null;
    this.port.postMessage({ type: "flushed", turnId, playedMs, lastChunkIdx });
  }

  process(_inputs, outputs) {
    const out = outputs[0]?.[0];
    if (!out) return true;
    if (this.activeTurnId === null || this.prebuffering) {
      out.fill(0);
      return true;
    }
    for (let i = 0; i < out.length; i++) {
      if (this.available === 0) {
        out[i] = 0;
        continue;
      }
      const s0 = this.ring[this.readPos];
      const nextIdx = (this.readPos + 1) % RING_CAPACITY;
      const s1 = this.available > 1 ? this.ring[nextIdx] : s0;
      out[i] = s0 + (s1 - s0) * this.frac;
      this.frac += this.step;
      const advance = Math.floor(this.frac);
      if (advance > 0) {
        const consumed = Math.min(advance, this.available);
        this.readPos = (this.readPos + consumed) % RING_CAPACITY;
        this.available -= consumed;
        this.playedSourceSamples += consumed;
        this.frac -= advance;
      }
    }
    if (this.eotPending && this.available === 0) {
      const turnId = this.activeTurnId;
      const playedMs = Math.round((this.playedSourceSamples * 1000) / SOURCE_RATE);
      const lastChunkIdx = this.lastChunkIdx;
      this.resetQueue();
      this.activeTurnId = null;
      this.port.postMessage({ type: "ended", turnId, playedMs, lastChunkIdx });
    }
    return true;
  }
}

registerProcessor("voice-playback", VoicePlaybackProcessor);

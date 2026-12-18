const FLUSH_SAMPLES = 4096;

class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.buffer = new Float32Array(FLUSH_SAMPLES);
    this.filled = 0;
    this.firstFrame = null;
  }

  process(inputs) {
    const channel = inputs[0][0];
    if (!channel) return true;
    if (this.firstFrame === null) {
      this.firstFrame = currentFrame;
      this.port.postMessage({ firstFrame: currentFrame });
    }
    this.buffer.set(channel, this.filled);
    this.filled += channel.length;
    if (this.filled >= FLUSH_SAMPLES) this.flush();
    return true;
  }

  flush() {
    this.port.postMessage({ samples: this.buffer.slice(0, this.filled) });
    this.filled = 0;
  }
}

registerProcessor("echo-capture", CaptureProcessor);

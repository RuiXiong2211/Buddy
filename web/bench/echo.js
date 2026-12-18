import { concatFloat32, encodeWav } from "./echo_wav.js";

const CONSTRAINTS = {
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
  channelCount: 1,
};
const LEAD_SECONDS = 0.5;
const TAIL_SECONDS = 2;

const startButton = document.getElementById("start");
const statusEl = document.getElementById("status");
const detailEl = document.getElementById("detail");
const warnEl = document.getElementById("warn");

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function setStatus(text) {
  statusEl.textContent = text;
}

function isChrome() {
  const brands = navigator.userAgentData?.brands ?? [];
  return brands.some((b) => b.brand === "Google Chrome");
}

async function openMic() {
  const stream = await navigator.mediaDevices.getUserMedia({ audio: CONSTRAINTS });
  const settings = stream.getAudioTracks()[0].getSettings();
  if (!settings.echoCancellation) {
    stream.getTracks().forEach((t) => t.stop());
    throw new Error("Chrome did not enable echo cancellation; the test is invalid.");
  }
  return { stream, settings };
}

async function loadPlayback(ctx) {
  const response = await fetch("/echo-monologue.wav");
  if (!response.ok) throw new Error("echo-monologue.wav is missing on the server.");
  return ctx.decodeAudioData(await response.arrayBuffer());
}

async function startCapture(ctx, stream) {
  await ctx.audioWorklet.addModule("/bench/echo_worklet.js");
  const node = new AudioWorkletNode(ctx, "echo-capture");
  const capture = { chunks: [], firstFrame: null };
  node.port.onmessage = (event) => {
    if (event.data.firstFrame !== undefined) capture.firstFrame = event.data.firstFrame;
    if (event.data.samples) capture.chunks.push(event.data.samples);
  };
  const source = ctx.createMediaStreamSource(stream);
  const mute = ctx.createGain();
  mute.gain.value = 0;
  source.connect(node).connect(mute).connect(ctx.destination);
  while (capture.firstFrame === null) await sleep(20);
  return capture;
}

function startPlayback(ctx, buffer) {
  const startTime = ctx.currentTime + LEAD_SECONDS;
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  source.connect(ctx.destination);
  const ended = new Promise((resolve) => (source.onended = resolve));
  source.start(startTime);
  return { startFrame: Math.round(startTime * ctx.sampleRate), ended };
}

async function showProgress(totalSeconds, signal) {
  const began = performance.now();
  while (!signal.done) {
    const elapsed = Math.round((performance.now() - began) / 1000);
    setStatus(`Playing and recording: ${elapsed} s of ${Math.round(totalSeconds)} s. Do not speak.`);
    await sleep(1000);
  }
}

async function upload(wav, meta) {
  setStatus("Uploading recording...");
  const response = await fetch("/upload", {
    method: "POST",
    headers: { "Content-Type": "audio/wav", "X-Echo-Meta": JSON.stringify(meta) },
    body: wav,
  });
  const body = await response.json();
  if (!response.ok) throw new Error(body.error ?? `upload failed (${response.status})`);
  return body.saved;
}

async function run() {
  const { stream, settings } = await openMic();
  const ctx = new AudioContext();
  try {
    const buffer = await loadPlayback(ctx);
    const capture = await startCapture(ctx, stream);
    const playback = startPlayback(ctx, buffer);
    const progress = { done: false };
    showProgress(buffer.duration, progress);
    await playback.ended;
    setStatus(`Playback finished. Recording the ${TAIL_SECONDS} s tail...`);
    await sleep(TAIL_SECONDS * 1000);
    progress.done = true;
    const samples = concatFloat32(capture.chunks);
    const meta = {
      sample_rate: ctx.sampleRate,
      playback_offset_ms: ((playback.startFrame - capture.firstFrame) / ctx.sampleRate) * 1000,
      playback_duration_ms: buffer.duration * 1000,
      recorded_seconds: samples.length / ctx.sampleRate,
      output_latency_s: ctx.outputLatency ?? null,
      base_latency_s: ctx.baseLatency,
      constraints: CONSTRAINTS,
      track_settings: {
        echoCancellation: settings.echoCancellation,
        noiseSuppression: settings.noiseSuppression,
        autoGainControl: settings.autoGainControl,
      },
      user_agent: navigator.userAgent,
    };
    const saved = await upload(encodeWav(samples, ctx.sampleRate), meta);
    setStatus("Done. The recording was uploaded; you can close this tab.");
    detailEl.hidden = false;
    detailEl.textContent = `Saved: ${saved}`;
  } finally {
    stream.getTracks().forEach((t) => t.stop());
    await ctx.close();
  }
}

startButton.addEventListener("click", async () => {
  startButton.disabled = true;
  try {
    await run();
  } catch (error) {
    setStatus(`Failed: ${error.message}. Reload the page to retry.`);
  }
});

if (!isChrome()) {
  warnEl.hidden = false;
  warnEl.textContent = "This does not look like Chrome. Use Chrome for this test.";
}

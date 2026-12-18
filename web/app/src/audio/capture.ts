import { CAPTURE_FRAME_MS } from "../protocol/messages";
import { PcmFrameChunker, computeRmsLevel } from "./resampler";

export const MIC_AUDIO_CONSTRAINTS: MediaTrackConstraints = {
  echoCancellation: true,
  noiseSuppression: true,
  autoGainControl: true,
  channelCount: 1,
};

export interface MicDeviceInfo {
  deviceId: string;
  label: string;
}

export interface MicCaptureOptions {
  deviceId?: string;
  workletUrl?: string;
  onFrame: (pcm16k: Int16Array, tsMs: number) => void;
  onLevel?: (level: number) => void;
  onDeviceChanged?: (label: string, sampleRate: number) => void;
  onEnded?: () => void;
}

export interface MicCaptureHandle {
  deviceLabel: string;
  sampleRate: number;
  setPaused: (paused: boolean) => void;
  stop: () => Promise<void>;
}

export type MicPermissionState = "granted" | "denied" | "prompt" | "unavailable";

export async function listMicDevices(): Promise<MicDeviceInfo[]> {
  if (!navigator.mediaDevices?.enumerateDevices) return [];
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices
    .filter((device) => device.kind === "audioinput")
    .map((device, index) => ({
      deviceId: device.deviceId,
      label: device.label || `Microphone ${index + 1}`,
    }));
}

export async function checkMicPermission(): Promise<MicPermissionState> {
  if (!navigator.mediaDevices?.getUserMedia) return "unavailable";
  try {
    if (navigator.permissions?.query) {
      const status = await navigator.permissions.query({
        name: "microphone" as PermissionName,
      });
      if (status.state === "granted" || status.state === "denied" || status.state === "prompt") {
        return status.state;
      }
    }
  } catch {
    return "prompt";
  }
  return "prompt";
}

export async function requestMicAccess(deviceId?: string): Promise<MediaStream> {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error("Microphone capture is unavailable in this browser.");
  }
  const constraints: MediaTrackConstraints = deviceId
    ? { ...MIC_AUDIO_CONSTRAINTS, deviceId: { exact: deviceId } }
    : { ...MIC_AUDIO_CONSTRAINTS };
  return navigator.mediaDevices.getUserMedia({ audio: constraints });
}

export async function startMicCapture(options: MicCaptureOptions): Promise<MicCaptureHandle> {
  const stream = await requestMicAccess(options.deviceId);
  const track = stream.getAudioTracks()[0];
  const deviceLabel = track?.label || "Default Microphone";
  let ctx: AudioContext | null = null;
  try {
    ctx = new AudioContext();
    if (ctx.state === "suspended") {
      await ctx.resume();
    }

    let paused = false;
    let tsMs = 0;
    let workletNode: AudioWorkletNode | null = null;
    let scriptNode: ScriptProcessorNode | null = null;

    const source = ctx.createMediaStreamSource(stream);
    const mute = ctx.createGain();
    mute.gain.value = 0;

    const workletUrl =
      options.workletUrl ?? new URL("./worklets/capture-worklet.js", window.location.href).href;

    if (ctx.audioWorklet) {
      await ctx.audioWorklet.addModule(workletUrl);
      workletNode = new AudioWorkletNode(ctx, "voice-capture");
      workletNode.port.onmessage = (event: MessageEvent) => {
        const data = event.data as { type?: string; samples?: Int16Array; level?: number } | null;
        if (!data || data.type !== "frame" || !data.samples || paused) return;
        options.onLevel?.(data.level ?? computeRmsLevel(data.samples));
        options.onFrame(data.samples, tsMs);
        tsMs += CAPTURE_FRAME_MS;
      };
      source.connect(workletNode).connect(mute).connect(ctx.destination);
    } else {
      const chunker = new PcmFrameChunker();
      scriptNode = ctx.createScriptProcessor(2048, 1, 1);
      const sampleRate = ctx.sampleRate;
      scriptNode.onaudioprocess = (event) => {
        if (paused) return;
        const input = event.inputBuffer.getChannelData(0);
        const frames = chunker.pushFloat(input, sampleRate);
        for (const frame of frames) {
          options.onLevel?.(computeRmsLevel(frame));
          options.onFrame(frame, tsMs);
          tsMs += CAPTURE_FRAME_MS;
        }
      };
      source.connect(scriptNode);
      scriptNode.connect(mute);
      mute.connect(ctx.destination);
    }

    const activeCtx = ctx;
    const handleDeviceChange = () => {
      options.onDeviceChanged?.(track?.label || deviceLabel, activeCtx.sampleRate);
    };

    if (track) {
      track.onended = () => {
        options.onEnded?.();
      };
    }
    navigator.mediaDevices?.addEventListener?.("devicechange", handleDeviceChange);

    return {
      deviceLabel,
      sampleRate: activeCtx.sampleRate,
      setPaused(nextPaused: boolean) {
        paused = nextPaused;
        workletNode?.port.postMessage({ type: "pause", paused: nextPaused });
      },
      async stop() {
        navigator.mediaDevices?.removeEventListener?.("devicechange", handleDeviceChange);
        if (track) track.onended = null;
        workletNode?.disconnect();
        scriptNode?.disconnect();
        source.disconnect();
        mute.disconnect();
        stream.getTracks().forEach((t) => t.stop());
        await activeCtx.close();
      },
    };
  } catch (err) {
    stream.getTracks().forEach((t) => t.stop());
    if (ctx) {
      await ctx.close().catch(() => undefined);
    }
    throw err;
  }
}

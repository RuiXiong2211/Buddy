import { useCallback, useEffect, useRef, useState } from "react";
import {
  checkMicPermission,
  listMicDevices,
  requestMicAccess,
  type MicDeviceInfo,
  type MicPermissionState,
} from "../audio/capture";
import { useMountedRef } from "./useMountedRef";

const DEFAULT_MICS: MicDeviceInfo[] = [{ deviceId: "default", label: "MacBook Pro Microphone" }];
const CHECK_MS = 3000;
const SAMPLE_MS = 60;

function stopStream(stream: MediaStream) {
  stream.getTracks().forEach((track) => track.stop());
}

function rmsLevel(analyser: AnalyserNode, samples: Float32Array<ArrayBuffer>): number {
  analyser.getFloatTimeDomainData(samples);
  let sum = 0;
  for (const sample of samples) sum += sample * sample;
  return Math.min(1, Math.sqrt(sum / samples.length) * 4);
}

export function useMicCheck(preferredId?: string) {
  const [mics, setMics] = useState<MicDeviceInfo[]>(DEFAULT_MICS);
  const [selectedMic, setSelectedMic] = useState("default");
  const [permission, setPermission] = useState<MicPermissionState>("prompt");
  const [message, setMessage] = useState("Click Check mic to test your microphone.");
  const [level, setLevel] = useState(0);
  const [checking, setChecking] = useState(false);
  const mountedRef = useMountedRef();
  const stopRef = useRef<(() => void) | null>(null);

  const stop = useCallback(() => {
    const current = stopRef.current;
    stopRef.current = null;
    current?.();
  }, []);

  useEffect(() => {
    void checkMicPermission().then((perm) => {
      if (mountedRef.current) setPermission(perm);
    });
    void listMicDevices().then((devices) => {
      if (!mountedRef.current || devices.length === 0) return;
      setMics(devices);
      const preferred = devices.find((device) => device.deviceId === preferredId);
      setSelectedMic((preferred ?? devices[0]).deviceId);
    });
    return stop;
  }, [mountedRef, preferredId, stop]);

  function meter(stream: MediaStream) {
    const ctx = new AudioContext();
    const source = ctx.createMediaStreamSource(stream);
    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    source.connect(analyser);
    const samples = new Float32Array(analyser.fftSize);
    setMessage("Listening… speak to test your microphone.");

    let finished = false;
    const finish = (completed: boolean) => {
      if (finished) return;
      finished = true;
      clearInterval(sampleTimer);
      clearTimeout(endTimer);
      if (stopRef.current === stopNow) stopRef.current = null;
      source.disconnect();
      stopStream(stream);
      void ctx.close().catch(() => undefined);
      if (!mountedRef.current) return;
      setLevel(0);
      setChecking(false);
      if (completed) setMessage("Microphone ready.");
    };
    const stopNow = () => finish(false);
    stopRef.current = stopNow;

    const sampleTimer = setInterval(() => {
      if (typeof analyser.getFloatTimeDomainData !== "function") return;
      const next = rmsLevel(analyser, samples);
      if (mountedRef.current) setLevel(next);
    }, SAMPLE_MS);
    const endTimer = setTimeout(() => finish(true), CHECK_MS);
  }

  async function toggleCheck() {
    if (checking) {
      stop();
      return;
    }
    setChecking(true);
    try {
      const stream = await requestMicAccess(selectedMic === "default" ? undefined : selectedMic);
      if (!mountedRef.current) {
        stopStream(stream);
        return;
      }
      setPermission("granted");
      const devices = await listMicDevices();
      if (mountedRef.current && devices.length > 0) setMics(devices);
      if (typeof AudioContext === "undefined") {
        stopStream(stream);
        setLevel(0);
        setMessage("Microphone permission granted.");
        setChecking(false);
        return;
      }
      meter(stream);
    } catch {
      if (!mountedRef.current) return;
      setPermission("denied");
      setMessage("Microphone permission denied or unavailable.");
      setLevel(0);
      setChecking(false);
    }
  }

  return {
    mics,
    selectedMic,
    setSelectedMic,
    permission,
    message,
    level,
    checking,
    toggleCheck,
    stop,
  };
}

export type MicCheck = ReturnType<typeof useMicCheck>;

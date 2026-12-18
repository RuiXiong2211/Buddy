import { memo, useEffect, useRef, useState } from "react";

export interface MicLevelBus {
  subscribe: (listener: (level: number) => void) => () => void;
  emit: (level: number) => void;
}

export function createMicLevelBus(): MicLevelBus {
  const listeners = new Set<(level: number) => void>();
  return {
    subscribe(listener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    emit(level) {
      for (const listener of listeners) {
        listener(level);
      }
    },
  };
}

export interface MicBar {
  height: number;
  on: boolean;
}

export function scaleMicLevel(rms: number): number {
  if (!Number.isFinite(rms) || rms <= 0.004) return 0;
  const clamped = Math.min(1, rms);
  return Math.min(1, Math.pow(clamped, 0.55) * 1.9);
}

export function levelToBars(level: number, active: boolean, barCount = 16): MicBar[] {
  const scaled = active ? scaleMicLevel(level) : 0;
  const mid = barCount / 2;
  const spreadDiv = barCount * 0.75;
  return Array.from({ length: barCount }, (_, index) => {
    const spread = 1 - Math.abs(index - mid) / spreadDiv;
    const height = active ? Math.max(18, Math.round(16 + scaled * 80 * spread)) : 20;
    return { height, on: active && height > 40 };
  });
}

interface MicMeterProps {
  bus: MicLevelBus;
  active: boolean;
  barCount?: number;
  minIntervalMs?: number;
}

export const MicMeter = memo(function MicMeter({
  bus,
  active,
  barCount = 16,
  minIntervalMs = 66,
}: MicMeterProps) {
  const [level, setLevel] = useState(0);
  const lastUpdateRef = useRef(0);
  const peakRef = useRef(0);

  useEffect(() => {
    lastUpdateRef.current = 0;
    peakRef.current = 0;
    if (!active) {
      setLevel(0);
      return;
    }
    return bus.subscribe((next) => {
      peakRef.current = Math.max(peakRef.current, next);
      const now = performance.now();
      if (lastUpdateRef.current > 0 && now - lastUpdateRef.current < minIntervalMs) return;
      lastUpdateRef.current = now;
      const emitted = peakRef.current;
      peakRef.current = 0;
      setLevel(emitted);
    });
  }, [active, bus, minIntervalMs]);

  const bars = levelToBars(level, active, barCount);

  return (
    <div className="meter" aria-hidden="true">
      {bars.map((bar, index) => (
        <i key={index} className={bar.on ? "on" : ""} style={{ height: `${bar.height}%` }} />
      ))}
    </div>
  );
});

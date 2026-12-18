import type { ToastmastersPreset } from "../api/types";

export type ChimeKind = "yellow" | "red" | "overtime";

export interface ToastmastersPresetConfig {
  readonly green: number;
  readonly yellow: number;
  readonly red: number;
  readonly over: number;
  readonly end: number;
}

export const TOASTMASTERS_PRESETS: Record<ToastmastersPreset, ToastmastersPresetConfig> = {
  tm_standard: { green: 300, yellow: 360, red: 420, over: 450, end: 510 },
  tm_topics: { green: 60, yellow: 90, red: 120, over: 150, end: 180 },
};

export const CHIME_WARNING_TEXT =
  "Chimes are recorded by the microphone unless headphones are used.";

const PEAK_GAIN = 0.08;

interface AudioParamLike {
  setValueAtTime(value: number, startTime: number): void;
  linearRampToValueAtTime(value: number, endTime: number): void;
}

interface OscillatorLike {
  type: OscillatorType;
  frequency: AudioParamLike;
  connect(destination: unknown): void;
  start(when?: number): void;
  stop(when?: number): void;
}

interface GainLike {
  gain: AudioParamLike;
  connect(destination: unknown): void;
}

export interface ChimeAudioContext {
  readonly currentTime: number;
  readonly state?: string;
  readonly destination: unknown;
  createOscillator(): OscillatorLike;
  createGain(): GainLike;
  resume?(): Promise<void> | void;
  close?(): Promise<void> | void;
}

interface NoteSpec {
  readonly freq: number;
  readonly durationS: number;
  readonly gapS: number;
  readonly wave: OscillatorType;
}

const CHIME_PATTERNS: Record<ChimeKind, readonly NoteSpec[]> = {
  yellow: [{ freq: 523.25, durationS: 0.18, gapS: 0, wave: "sine" }],
  red: [
    { freq: 659.25, durationS: 0.15, gapS: 0.04, wave: "sine" },
    { freq: 783.99, durationS: 0.18, gapS: 0, wave: "sine" },
  ],
  overtime: [
    { freq: 880, durationS: 0.13, gapS: 0.04, wave: "triangle" },
    { freq: 783.99, durationS: 0.13, gapS: 0.04, wave: "triangle" },
    { freq: 880, durationS: 0.16, gapS: 0, wave: "triangle" },
  ],
};

function defaultAudioContextFactory(): ChimeAudioContext | null {
  if (typeof AudioContext === "undefined") return null;
  return new AudioContext() as unknown as ChimeAudioContext;
}

export class TimingChimePlayer {
  private readonly factory: () => ChimeAudioContext | null;
  private ctx: ChimeAudioContext | null = null;
  private readonly played = new Set<ChimeKind>();

  constructor(factory: () => ChimeAudioContext | null = defaultAudioContextFactory) {
    this.factory = factory;
  }

  reset(): void {
    this.played.clear();
  }

  seedElapsed(elapsedSeconds: number, preset: ToastmastersPreset): void {
    const cfg = TOASTMASTERS_PRESETS[preset];
    if (elapsedSeconds >= cfg.yellow) this.played.add("yellow");
    if (elapsedSeconds >= cfg.red) this.played.add("red");
    if (elapsedSeconds >= cfg.over) this.played.add("overtime");
  }

  checkAndPlay(params: {
    elapsedSeconds: number;
    preset: ToastmastersPreset;
    enabled: boolean;
    active: boolean;
    serverSignals?: readonly string[];
  }): ChimeKind | null {
    if (!params.enabled || !params.active) return null;
    const cfg = TOASTMASTERS_PRESETS[params.preset];
    const signals = params.serverSignals ?? [];
    const due: ChimeKind | null =
      (params.elapsedSeconds >= cfg.over || signals.includes("overtime")) &&
      !this.played.has("overtime")
        ? "overtime"
        : (params.elapsedSeconds >= cfg.red || signals.includes("red")) && !this.played.has("red")
          ? "red"
          : (params.elapsedSeconds >= cfg.yellow || signals.includes("yellow")) &&
              !this.played.has("yellow")
            ? "yellow"
            : null;
    if (!due) return null;
    this.played.add(due);
    this.playTone(due);
    return due;
  }

  playTone(kind: ChimeKind): void {
    const ctx = this.ensureContext();
    if (!ctx) return;
    if (ctx.state === "suspended") {
      try {
        void ctx.resume?.();
      } catch {
        undefined;
      }
    }
    let cursor = ctx.currentTime;
    for (const note of CHIME_PATTERNS[kind]) {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = note.wave;
      osc.frequency.setValueAtTime(note.freq, cursor);
      gain.gain.setValueAtTime(0.0001, cursor);
      gain.gain.linearRampToValueAtTime(PEAK_GAIN, cursor + 0.015);
      gain.gain.linearRampToValueAtTime(0.0001, cursor + note.durationS);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start(cursor);
      osc.stop(cursor + note.durationS + 0.01);
      cursor += note.durationS + note.gapS;
    }
  }

  close(): void {
    const ctx = this.ctx;
    this.ctx = null;
    if (ctx?.close) {
      try {
        void ctx.close();
      } catch {
        undefined;
      }
    }
  }

  private ensureContext(): ChimeAudioContext | null {
    if (!this.ctx) {
      try {
        this.ctx = this.factory();
      } catch {
        return null;
      }
    }
    return this.ctx;
  }
}

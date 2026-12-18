import { useEffect, useRef, useState } from "react";

export const DEFAULT_WORDS_PER_SEC = 2.75;
export const DEFAULT_MS_PER_WORD = 1000 / DEFAULT_WORDS_PER_SEC;
export const MIN_MS_PER_WORD = 25;
export const MIN_RENDER_INTERVAL_MS = 50;

export interface SmoothRevealSnapshot {
  fullText: string;
  settledText: string;
  newestWord: string;
  isRevealing: boolean;
  revealedCount: number;
  totalCount: number;
}

export interface SmoothRevealSchedulerOptions {
  nowMs?: () => number;
  wordsPerSec?: number;
  minRenderIntervalMs?: number;
  reducedMotion?: boolean;
}

function tokenizeWords(text: string): string[] {
  if (!text) return [];
  return text.match(/\S+\s*/g) ?? [];
}

function buildSnapshot(tokens: string[], revealedCount: number): SmoothRevealSnapshot {
  const clamped = Math.max(0, Math.min(revealedCount, tokens.length));
  if (clamped === 0) {
    return {
      fullText: "",
      settledText: "",
      newestWord: "",
      isRevealing: tokens.length > 0,
      revealedCount: 0,
      totalCount: tokens.length,
    };
  }
  const settledText = tokens.slice(0, clamped - 1).join("");
  const newestWord = tokens[clamped - 1] ?? "";
  return {
    fullText: settledText + newestWord,
    settledText,
    newestWord,
    isRevealing: clamped < tokens.length,
    revealedCount: clamped,
    totalCount: tokens.length,
  };
}

export class SmoothRevealScheduler {
  private readonly nowMs: () => number;
  private readonly defaultMsPerWord: number;
  private readonly minRenderIntervalMs: number;
  private reducedMotion: boolean;
  private targetText = "";
  private tokens: string[] = [];
  private revealedCount = 0;
  private msPerWord: number;
  private lastRevealAt = 0;
  private lastEmitAt = -Infinity;
  private lastEmittedCount = -1;
  private lastEmittedText = "";

  constructor(options: SmoothRevealSchedulerOptions = {}) {
    this.nowMs = options.nowMs ?? (() => performance.now());
    const wps = options.wordsPerSec ?? DEFAULT_WORDS_PER_SEC;
    this.defaultMsPerWord = 1000 / wps;
    this.msPerWord = this.defaultMsPerWord;
    this.minRenderIntervalMs = options.minRenderIntervalMs ?? MIN_RENDER_INTERVAL_MS;
    this.reducedMotion = Boolean(options.reducedMotion);
  }

  setReducedMotion(reduced: boolean): void {
    this.reducedMotion = reduced;
    if (reduced && this.revealedCount < this.tokens.length) {
      this.revealedCount = this.tokens.length;
    }
  }

  getSnapshot(): SmoothRevealSnapshot {
    return buildSnapshot(this.tokens, this.revealedCount);
  }

  pushPartial(text: string, clauseMs?: number): SmoothRevealSnapshot {
    const now = this.nowMs();
    if (!text) {
      return this.stopImmediate("");
    }
    const nextTokens = tokenizeWords(text);
    const isPrefix =
      this.targetText.length > 0 &&
      text.startsWith(this.targetText) &&
      nextTokens.length >= this.tokens.length;

    if (this.reducedMotion) {
      this.targetText = text;
      this.tokens = nextTokens;
      this.revealedCount = nextTokens.length;
      this.lastRevealAt = now;
      this.lastEmitAt = now;
      this.lastEmittedCount = this.revealedCount;
      this.lastEmittedText = text;
      return this.getSnapshot();
    }

    if (isPrefix) {
      const prevCount = this.tokens.length;
      const newWords = Math.max(0, nextTokens.length - prevCount);
      this.targetText = text;
      this.tokens = nextTokens;
      if (newWords === 0) {
        return this.getSnapshot();
      }
      const targetDurationMs =
        typeof clauseMs === "number" && Number.isFinite(clauseMs) && clauseMs > 0
          ? clauseMs
          : newWords * this.defaultMsPerWord;
      const hadPending = prevCount > this.revealedCount;
      const pendingWords = Math.max(1, nextTokens.length - this.revealedCount);
      if (hadPending) {
        this.msPerWord = Math.max(
          MIN_MS_PER_WORD,
          Math.min(this.defaultMsPerWord, targetDurationMs / pendingWords),
        );
      } else {
        this.msPerWord = Math.max(MIN_MS_PER_WORD, targetDurationMs / newWords);
        this.lastRevealAt = now;
      }
      if (this.revealedCount === 0 && nextTokens.length > 0) {
        this.revealedCount = 1;
        this.lastRevealAt = now;
      }
      this.lastEmitAt = now;
      this.lastEmittedCount = this.revealedCount;
      this.lastEmittedText = this.getSnapshot().fullText;
      return this.getSnapshot();
    }

    this.targetText = text;
    this.tokens = nextTokens;
    this.revealedCount = nextTokens.length > 0 ? 1 : 0;
    const totalWords = Math.max(1, nextTokens.length);
    const targetDurationMs =
      typeof clauseMs === "number" && Number.isFinite(clauseMs) && clauseMs > 0
        ? clauseMs
        : totalWords * this.defaultMsPerWord;
    this.msPerWord = Math.max(MIN_MS_PER_WORD, targetDurationMs / totalWords);
    this.lastRevealAt = now;
    this.lastEmitAt = now;
    this.lastEmittedCount = this.revealedCount;
    this.lastEmittedText = this.getSnapshot().fullText;
    return this.getSnapshot();
  }

  tick(nowOverride?: number): { changed: boolean; snapshot: SmoothRevealSnapshot } {
    const now = nowOverride ?? this.nowMs();
    if (this.revealedCount >= this.tokens.length) {
      return { changed: false, snapshot: this.getSnapshot() };
    }
    if (this.reducedMotion) {
      this.revealedCount = this.tokens.length;
      this.lastEmitAt = now;
      this.lastEmittedCount = this.revealedCount;
      const snap = this.getSnapshot();
      this.lastEmittedText = snap.fullText;
      return { changed: true, snapshot: snap };
    }
    const elapsed = now - this.lastRevealAt;
    if (elapsed < this.msPerWord) {
      return { changed: false, snapshot: this.getSnapshot() };
    }
    const step = Math.floor(elapsed / this.msPerWord);
    const nextCount = Math.min(this.tokens.length, this.revealedCount + step);
    this.revealedCount = nextCount;
    this.lastRevealAt += step * this.msPerWord;
    const finished = nextCount >= this.tokens.length;
    if (nextCount === this.lastEmittedCount) {
      return { changed: false, snapshot: this.getSnapshot() };
    }
    if (!finished && now - this.lastEmitAt < this.minRenderIntervalMs) {
      return { changed: false, snapshot: this.getSnapshot() };
    }
    this.lastEmitAt = now;
    this.lastEmittedCount = nextCount;
    const snap = this.getSnapshot();
    this.lastEmittedText = snap.fullText;
    return { changed: true, snapshot: snap };
  }

  snapFinal(finalText: string): SmoothRevealSnapshot {
    const now = this.nowMs();
    this.targetText = finalText;
    this.tokens = tokenizeWords(finalText);
    this.revealedCount = this.tokens.length;
    this.lastRevealAt = now;
    this.lastEmitAt = now;
    this.lastEmittedCount = this.revealedCount;
    this.lastEmittedText = finalText;
    return this.getSnapshot();
  }

  stopImmediate(committedText = ""): SmoothRevealSnapshot {
    return this.snapFinal(committedText);
  }

  get lastEmitted(): string {
    return this.lastEmittedText;
  }
}

function detectReducedMotion(): boolean {
  if (typeof window === "undefined" || typeof window.matchMedia !== "function") {
    return false;
  }
  return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
}

export interface UseSmoothRevealOptions {
  text: string | null;
  clauseMs?: number;
  active: boolean;
  turnKey?: string | number;
  reducedMotion?: boolean;
}

export function useSmoothReveal(options: UseSmoothRevealOptions): SmoothRevealSnapshot {
  const { text, clauseMs, active, turnKey, reducedMotion } = options;
  const effectiveReduced = reducedMotion ?? detectReducedMotion();
  const schedulerRef = useRef<SmoothRevealScheduler | null>(null);
  if (schedulerRef.current === null) {
    schedulerRef.current = new SmoothRevealScheduler({ reducedMotion: effectiveReduced });
  }
  const [snapshot, setSnapshot] = useState<SmoothRevealSnapshot>(() =>
    schedulerRef.current!.getSnapshot(),
  );
  const lastTurnKeyRef = useRef<string | number | undefined>(turnKey);

  useEffect(() => {
    const scheduler = schedulerRef.current!;
    scheduler.setReducedMotion(effectiveReduced);
    if (!active || !text) {
      const next = scheduler.stopImmediate("");
      setSnapshot(next);
      lastTurnKeyRef.current = turnKey;
      return;
    }
    if (lastTurnKeyRef.current !== turnKey) {
      scheduler.stopImmediate("");
      lastTurnKeyRef.current = turnKey;
    }
    const next = scheduler.pushPartial(text, clauseMs);
    setSnapshot(next);

    if (!next.isRevealing) {
      return;
    }
    let rafId = 0;
    let cancelled = false;
    const loop = () => {
      if (cancelled) return;
      const result = scheduler.tick();
      if (result.changed) {
        setSnapshot(result.snapshot);
      }
      if (result.snapshot.isRevealing) {
        rafId = window.requestAnimationFrame(loop);
      }
    };
    rafId = window.requestAnimationFrame(loop);
    return () => {
      cancelled = true;
      window.cancelAnimationFrame(rafId);
    };
  }, [text, clauseMs, active, turnKey, effectiveReduced]);

  return snapshot;
}

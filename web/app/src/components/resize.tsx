import {
  Children,
  useCallback,
  useRef,
  useState,
  type CSSProperties,
  type KeyboardEvent,
  type PointerEvent,
  type ReactNode,
} from "react";
import "../styles/resize.css";

function readStored(key: string): number | null {
  try {
    const raw = window.localStorage.getItem(key);
    const value = raw === null ? Number.NaN : Number(raw);
    return Number.isFinite(value) ? value : null;
  } catch {
    return null;
  }
}

function writeStored(key: string, value: number): void {
  try {
    window.localStorage.setItem(key, String(value));
  } catch {
    return;
  }
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function usePersistedNumber(
  key: string,
  fallback: number,
  min: number,
  max: number,
): [number, (next: number) => void] {
  const [value, setValue] = useState(() => clamp(readStored(key) ?? fallback, min, max));
  const update = useCallback(
    (next: number) => {
      const bounded = Math.round(clamp(next, min, max) * 1000) / 1000;
      setValue(bounded);
      writeStored(key, bounded);
    },
    [key, min, max],
  );
  return [value, update];
}

function capture(event: PointerEvent<HTMLElement>): void {
  event.currentTarget.setPointerCapture?.(event.pointerId);
}

const SPLIT_MIN = 0.3;
const SPLIT_MAX = 0.7;
const SPLIT_DEFAULT = 0.45;
const SPLIT_STEP = 0.02;

export interface SplitViewProps {
  storageKey: string;
  children: [ReactNode, ReactNode];
}

export function SplitView({ storageKey, children }: SplitViewProps) {
  const [left, right] = Children.toArray(children);
  const [ratio, setRatio] = usePersistedNumber(storageKey, SPLIT_DEFAULT, SPLIT_MIN, SPLIT_MAX);
  const containerRef = useRef<HTMLDivElement | null>(null);
  const dragging = useRef(false);

  function onPointerDown(event: PointerEvent<HTMLElement>) {
    dragging.current = true;
    capture(event);
    event.preventDefault();
  }

  function onPointerMove(event: PointerEvent<HTMLElement>) {
    const box = containerRef.current?.getBoundingClientRect();
    if (!dragging.current || !box || box.width === 0) return;
    setRatio((event.clientX - box.left) / box.width);
  }

  function onPointerUp() {
    dragging.current = false;
  }

  function onKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.key === "ArrowLeft") setRatio(ratio - SPLIT_STEP);
    else if (event.key === "ArrowRight") setRatio(ratio + SPLIT_STEP);
    else if (event.key === "Home") setRatio(SPLIT_MIN);
    else if (event.key === "End") setRatio(SPLIT_MAX);
    else return;
    event.preventDefault();
  }

  const style = {
    "--split-left": `${ratio}fr`,
    "--split-right": `${1 - ratio}fr`,
  } as CSSProperties;

  return (
    <div className="work split" ref={containerRef} style={style}>
      {left}
      <div
        className="split-handle"
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize conversation and workspace"
        aria-valuemin={Math.round(SPLIT_MIN * 100)}
        aria-valuemax={Math.round(SPLIT_MAX * 100)}
        aria-valuenow={Math.round(ratio * 100)}
        tabIndex={0}
        title="Drag to resize, double-click to reset"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onDoubleClick={() => setRatio(SPLIT_DEFAULT)}
        onKeyDown={onKeyDown}
      />
      {right}
    </div>
  );
}

const HEIGHT_STEP = 40;

export interface HeightHandleProps {
  value: number;
  min: number;
  max: number;
  defaultValue: number;
  onChange: (next: number) => void;
}

export function HeightHandle({ value, min, max, defaultValue, onChange }: HeightHandleProps) {
  const start = useRef<{ y: number; height: number } | null>(null);

  function onPointerDown(event: PointerEvent<HTMLElement>) {
    start.current = { y: event.clientY, height: value };
    capture(event);
    event.preventDefault();
  }

  function onPointerMove(event: PointerEvent<HTMLElement>) {
    if (!start.current) return;
    onChange(start.current.height + event.clientY - start.current.y);
  }

  function onPointerUp() {
    start.current = null;
  }

  function onKeyDown(event: KeyboardEvent<HTMLElement>) {
    if (event.key === "ArrowUp") onChange(value - HEIGHT_STEP);
    else if (event.key === "ArrowDown") onChange(value + HEIGHT_STEP);
    else if (event.key === "Home") onChange(min);
    else if (event.key === "End") onChange(max);
    else return;
    event.preventDefault();
  }

  return (
    <div
      className="height-handle"
      role="separator"
      aria-orientation="horizontal"
      aria-label="Resize notes and diagram height"
      aria-valuemin={min}
      aria-valuemax={max}
      aria-valuenow={value}
      tabIndex={0}
      title="Drag to resize, double-click to reset"
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
      onDoubleClick={() => onChange(defaultValue)}
      onKeyDown={onKeyDown}
    />
  );
}

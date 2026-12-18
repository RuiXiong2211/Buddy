from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from voice_agent.audio.layout import (
    AGENT,
    MIX_RATE,
    USER,
    effective_samples,
    read_index,
    segment_path,
)
from voice_agent.audio.wav import HEADER_BYTES, SAMPLE_BYTES, wav_header

BLOCK_FRAMES = MIX_RATE
FRAME_BYTES = 2 * SAMPLE_BYTES


@dataclass(frozen=True, slots=True)
class Placed:
    path: Path
    rate: int
    out_start: int
    out_len: int
    src_samples: int


@dataclass(frozen=True, slots=True)
class Timeline:
    user: tuple[Placed, ...]
    agent: tuple[Placed, ...]
    total_frames: int

    @property
    def duration_ms(self) -> int:
        return -(-self.total_frames * 1000 // MIX_RATE)

    @property
    def wav_size(self) -> int:
        return HEADER_BYTES + self.total_frames * FRAME_BYTES


def _file_samples(path: Path) -> int:
    try:
        return max(0, (path.stat().st_size - HEADER_BYTES) // SAMPLE_BYTES)
    except OSError:
        return 0


def _place_stream(audio_dir: Path, segments: list[dict[str, Any]]) -> tuple[Placed, ...]:
    ordered = sorted(segments, key=lambda seg: (seg["start_session_ms"], seg["segment"]))
    placed: list[Placed] = []
    for idx, seg in enumerate(ordered):
        path = segment_path(audio_dir, seg)
        limit = min(effective_samples(seg), _file_samples(path))
        if idx + 1 < len(ordered):
            gap_ms = ordered[idx + 1]["start_session_ms"] - seg["start_session_ms"]
            limit = min(limit, max(0, gap_ms) * seg["rate"] // 1000)
        if limit <= 0:
            continue
        placed.append(
            Placed(
                path=path,
                rate=seg["rate"],
                out_start=seg["start_session_ms"] * MIX_RATE // 1000,
                out_len=limit * MIX_RATE // seg["rate"],
                src_samples=limit,
            )
        )
    return tuple(placed)


def plan_timeline(audio_dir: Path, index: dict[str, Any] | None = None) -> Timeline:
    segments = (read_index(audio_dir) if index is None else index)["segments"]
    user = _place_stream(audio_dir, [seg for seg in segments if seg["stream"] == USER])
    agent = _place_stream(audio_dir, [seg for seg in segments if seg["stream"] == AGENT])
    total = max((p.out_start + p.out_len for p in (*user, *agent)), default=0)
    return Timeline(user=user, agent=agent, total_frames=total)


def _load(path: Path, first: int, count: int) -> np.ndarray:
    data = np.fromfile(path, dtype="<i2", count=count, offset=HEADER_BYTES + first * SAMPLE_BYTES)
    if len(data) < count:
        data = np.pad(data, (0, count - len(data)))
    return data


def _read_placed(item: Placed, first: int, stop: int) -> np.ndarray:
    if item.rate == MIX_RATE:
        return _load(item.path, first, stop - first)
    positions = np.arange(first, stop, dtype=np.float64) * item.rate / MIX_RATE
    base = np.floor(positions).astype(np.int64)
    low = int(base[0])
    high = min(item.src_samples - 1, int(base[-1]) + 1)
    src = _load(item.path, low, high - low + 1).astype(np.float64)
    left = np.clip(base - low, 0, len(src) - 1)
    right = np.clip(base + 1 - low, 0, len(src) - 1)
    frac = positions - base
    return np.rint(src[left] * (1.0 - frac) + src[right] * frac).astype("<i2")


def _paint(column: np.ndarray, items: tuple[Placed, ...], lo: int, hi: int) -> None:
    for item in items:
        start, stop = max(lo, item.out_start), min(hi, item.out_start + item.out_len)
        if start < stop:
            column[start - lo : stop - lo] = _read_placed(
                item, start - item.out_start, stop - item.out_start
            )


def render_pcm(timeline: Timeline, first_frame: int, stop_frame: int) -> Iterator[bytes]:
    stop_frame = min(stop_frame, timeline.total_frames)
    for lo in range(first_frame, stop_frame, BLOCK_FRAMES):
        hi = min(stop_frame, lo + BLOCK_FRAMES)
        block = np.zeros((hi - lo, 2), dtype="<i2")
        _paint(block[:, 0], timeline.user, lo, hi)
        _paint(block[:, 1], timeline.agent, lo, hi)
        yield block.tobytes()


def iter_wav_range(timeline: Timeline, start: int, stop: int) -> Iterator[bytes]:
    stop = min(stop, timeline.wav_size)
    if start < HEADER_BYTES:
        header = wav_header(timeline.total_frames * FRAME_BYTES, MIX_RATE, 2)
        yield header[start : min(stop, HEADER_BYTES)]
        start = HEADER_BYTES
    if start >= stop:
        return
    first = (start - HEADER_BYTES) // FRAME_BYTES
    skip = (start - HEADER_BYTES) - first * FRAME_BYTES
    last = -(-(stop - HEADER_BYTES) // FRAME_BYTES)
    remaining = stop - start
    for chunk in render_pcm(timeline, first, last):
        chunk = chunk[skip:]
        skip = 0
        chunk = chunk[:remaining]
        remaining -= len(chunk)
        yield chunk
        if remaining <= 0:
            return

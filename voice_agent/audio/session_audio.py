import contextlib
import logging
import os
import queue
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from voice_agent.audio.fsync import full_fsync
from voice_agent.audio.layout import (
    AGENT,
    STREAM_RATES,
    USER,
    empty_index,
    read_index,
    segment_filename,
    write_index,
)
from voice_agent.audio.mix import plan_timeline
from voice_agent.audio.wav import SAMPLE_BYTES, open_new_wav, rewrite_header
from voice_agent.config.audio import (
    FSYNC_EVERY_AUDIO_S,
    GAP_TOLERANCE_MS,
    MIN_FREE_DISK_BYTES,
    WRITER_JOIN_TIMEOUT_S,
    WRITER_QUEUE_MAX,
)
from voice_agent.fsutil import ensure_private_dir

logger = logging.getLogger(__name__)

SAVE_WARNING: dict[str, Any] = {
    "type": "warning",
    "code": "audio_save_failed",
    "message": "Audio recording could not keep up or the disk is full; part of this session's "
    "audio may be missing.",
    "recoverable": True,
}
DISABLED_WARNING: dict[str, Any] = {
    "type": "warning",
    "code": "audio_disabled",
    "message": "Audio is not being recorded for this session: less than 2 GB of disk space is "
    "free. The session continues without audio.",
    "recoverable": True,
}


@dataclass(slots=True)
class _Open:
    num: int
    stream: str
    start_ms: int
    rate: int
    turn_id: int | None = None
    turn_offset_ms: int = 0
    samples: int = 0
    clip_samples: int | None = None

    def end_ms(self) -> int:
        count = self.samples if self.clip_samples is None else min(self.samples, self.clip_samples)
        return self.start_ms + count * 1000 // self.rate


@dataclass(slots=True)
class _StreamState:
    current: _Open | None = None
    last_end_ms: int | None = None
    prev_end_ms: int = 0


@dataclass(slots=True)
class _FileState:
    fd: int
    entry: dict[str, Any]
    unsynced: int = 0


def _default_disk_free(path: Path) -> int:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


@dataclass(slots=True)
class _WriterThread:
    audio_dir: Path
    commands: queue.Queue[tuple[Any, ...]]
    on_failure: Callable[[], None]
    index: dict[str, Any] = field(default_factory=empty_index)
    files: dict[int, _FileState] = field(default_factory=dict)
    failed: bool = False

    def run(self) -> None:
        while True:
            cmd = self.commands.get()
            if cmd[0] == "stop":
                self._finish()
                return
            if self.failed:
                continue
            try:
                self._apply(cmd)
            except OSError:
                logger.exception("audio writer failed in %s", self.audio_dir)
                self.failed = True
                self.on_failure()
                self._abandon_files()

    def _apply(self, cmd: tuple[Any, ...]) -> None:
        name = cmd[0]
        if name == "open":
            self._open(cmd[1])
        elif name == "pcm":
            self._append(cmd[1], cmd[2])
        elif name == "close":
            self._close(cmd[1])
        elif name == "meta":
            self._meta(cmd[1], cmd[2])

    def _entry(self, num: int) -> dict[str, Any] | None:
        return next((seg for seg in self.index["segments"] if seg["segment"] == num), None)

    def _open(self, entry: dict[str, Any]) -> None:
        self.index["segments"].append(entry)
        write_index(self.audio_dir, self.index)
        path = self.audio_dir / segment_filename(entry["stream"], entry["segment"])
        self.files[entry["segment"]] = _FileState(open_new_wav(path, entry["rate"]), entry)

    def _append(self, num: int, data: bytes) -> None:
        state = self.files.get(num)
        if state is None:
            return
        view = memoryview(data)
        written = 0
        while written < len(view):
            written += os.write(state.fd, view[written:])
        count = len(data) // SAMPLE_BYTES
        state.entry["samples"] += count
        state.unsynced += count
        if state.unsynced >= state.entry["rate"] * FSYNC_EVERY_AUDIO_S:
            self._sync(state)

    def _sync(self, state: _FileState) -> None:
        rewrite_header(state.fd, state.entry["samples"], state.entry["rate"])
        full_fsync(state.fd)
        state.unsynced = 0
        write_index(self.audio_dir, self.index)

    def _close(self, num: int) -> None:
        state = self.files.pop(num, None)
        if state is None:
            return
        try:
            rewrite_header(state.fd, state.entry["samples"], state.entry["rate"])
            full_fsync(state.fd)
        finally:
            os.close(state.fd)
        state.entry["closed"] = True
        write_index(self.audio_dir, self.index)

    def _meta(self, num: int, fields: dict[str, Any]) -> None:
        entry = self._entry(num)
        if entry is None:
            return
        entry.update(fields)
        write_index(self.audio_dir, self.index)

    def _abandon_files(self) -> None:
        for state in self.files.values():
            try:
                rewrite_header(state.fd, state.entry["samples"], state.entry["rate"])
            except OSError:
                pass
            try:
                os.close(state.fd)
            except OSError:
                pass
        self.files.clear()

    def _finish(self) -> None:
        if self.failed:
            return
        try:
            for num in list(self.files):
                self._close(num)
            write_index(self.audio_dir, self.index)
        except OSError:
            logger.exception("audio writer failed to finish %s", self.audio_dir)
            self.failed = True
            self.on_failure()
            self._abandon_files()


class SessionAudioWriter:
    def __init__(
        self,
        audio_dir: Path,
        *,
        warn: Callable[[dict[str, Any]], None] | None = None,
        loop: Any | None = None,
        min_free_bytes: int = MIN_FREE_DISK_BYTES,
        disk_free: Callable[[Path], int] = _default_disk_free,
        queue_max: int = WRITER_QUEUE_MAX,
    ) -> None:
        self._dir = audio_dir
        self._warn_cb = warn
        self._loop = loop
        self._min_free = min_free_bytes
        self._disk_free = disk_free
        self._commands: queue.Queue[tuple[Any, ...]] = queue.Queue(maxsize=queue_max)
        self._streams = {USER: _StreamState(), AGENT: _StreamState()}
        self._turns: dict[int, list[_Open]] = {}
        self._next_segment = 1
        self._warned = False
        self._failed = False
        self._dropped = 0
        self._thread: threading.Thread | None = None
        self._worker: _WriterThread | None = None
        self.enabled = False
        self.refusal: dict[str, Any] | None = None

    @property
    def dropped_chunks(self) -> int:
        return self._dropped

    @property
    def failed(self) -> bool:
        return self._failed

    def _emit(self, payload: dict[str, Any]) -> None:
        if self._warn_cb is None:
            return
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self._warn_cb, dict(payload))
            return
        self._warn_cb(dict(payload))

    def _warn_once(self, payload: dict[str, Any]) -> None:
        if self._warned:
            return
        self._warned = True
        self._emit(payload)

    def _thread_failed(self) -> None:
        self._failed = True
        self._warn_once(SAVE_WARNING)

    def start(self, *, resume: bool = False) -> bool:
        try:
            free = self._disk_free(self._dir)
            if free < self._min_free:
                logger.warning("audio recording disabled: only %d bytes free", free)
                self.refusal = dict(DISABLED_WARNING)
                return False
            ensure_private_dir(self._dir)
        except OSError:
            logger.exception("audio recording disabled: cannot prepare %s", self._dir)
            self._warn_once(SAVE_WARNING)
            return False
        self._worker = _WriterThread(self._dir, self._commands, self._thread_failed)
        if resume:
            self._worker.index = read_index(self._dir)
            segments = self._worker.index["segments"]
            self._next_segment = max((seg["segment"] for seg in segments), default=0) + 1
        self._thread = threading.Thread(target=self._worker.run, name="audio-writer", daemon=True)
        self._thread.start()
        self.enabled = True
        return True

    def _put(self, cmd: tuple[Any, ...]) -> bool:
        try:
            self._commands.put_nowait(cmd)
        except queue.Full:
            self._dropped += 1
            if self._dropped == 1:
                logger.warning("audio writer queue is full; dropping audio for %s", self._dir)
            self._warn_once(SAVE_WARNING)
            return False
        return True

    def _active(self) -> bool:
        return self.enabled and not self._failed

    def _close_current(self, state: _StreamState) -> None:
        cur = state.current
        if cur is None:
            return
        state.current = None
        state.prev_end_ms = cur.end_ms()
        self._put(("close", cur.num))

    def _open_segment(
        self, stream: str, start_ms: int, turn_id: int | None, offset: int
    ) -> _Open | None:
        seg = _Open(
            num=self._next_segment,
            stream=stream,
            start_ms=start_ms,
            rate=STREAM_RATES[stream],
            turn_id=turn_id,
            turn_offset_ms=offset,
        )
        self._next_segment += 1
        entry: dict[str, Any] = {
            "segment": seg.num,
            "stream": stream,
            "rate": seg.rate,
            "start_session_ms": start_ms,
            "samples": 0,
            "closed": False,
        }
        if turn_id is not None:
            entry.update(turn_id=turn_id, turn_offset_ms=offset)
            self._turns.setdefault(turn_id, []).append(seg)
        return seg if self._put(("open", entry)) else None

    def _segment_for(
        self, stream: str, session_ms: int, turn_id: int | None, offset: int
    ) -> _Open | None:
        state = self._streams[stream]
        cur = state.current
        if cur is not None:
            contiguous = cur.turn_id == turn_id and session_ms - cur.end_ms() <= GAP_TOLERANCE_MS
            if contiguous:
                return cur
            self._close_current(state)
        start = session_ms if stream == USER else max(session_ms, state.prev_end_ms)
        state.current = self._open_segment(stream, max(0, start), turn_id, offset)
        return state.current

    def _write(
        self, stream: str, pcm: bytes, session_ms: int, turn_id: int | None, offset: int
    ) -> None:
        if not self._active() or not pcm:
            return
        seg = self._segment_for(stream, session_ms, turn_id, offset)
        if seg is None:
            return
        if not self._put(("pcm", seg.num, pcm)):
            self._streams[stream].current = None
            return
        seg.samples += len(pcm) // SAMPLE_BYTES
        self._streams[stream].last_end_ms = seg.end_ms()

    def write_user(self, pcm: bytes, session_ms: int) -> None:
        self._write(USER, pcm, session_ms, None, 0)

    def write_agent(self, pcm: bytes, session_ms: int, turn_id: int, turn_offset_ms: int) -> None:
        self._write(AGENT, pcm, session_ms, turn_id, turn_offset_ms)

    def rotate(self) -> None:
        for state in self._streams.values():
            self._close_current(state)
            state.prev_end_ms = 0

    def note_agent_stop(self) -> None:
        state = self._streams[AGENT]
        self._close_current(state)
        state.prev_end_ms = 0

    def mark_played(self, turn_id: int, played_ms: int) -> None:
        for seg in self._turns.get(turn_id, []):
            clip = max(0, played_ms - seg.turn_offset_ms) * seg.rate // 1000
            seg.clip_samples = clip
            self._put(("meta", seg.num, {"played_ms": played_ms, "clip_samples": clip}))

    def user_end_ms(self) -> int | None:
        return self._streams[USER].last_end_ms

    def turn_span(self, turn_id: int) -> tuple[int, int] | None:
        segs = [seg for seg in self._turns.get(turn_id, []) if seg.samples > 0]
        if not segs:
            return None
        return min(seg.start_ms for seg in segs), max(seg.end_ms() for seg in segs)

    def close(self) -> dict[str, Any]:
        if self._thread is not None:
            self.rotate()
            with contextlib.suppress(queue.Full):
                self._commands.put(("stop",), timeout=WRITER_JOIN_TIMEOUT_S)
            self._thread.join(timeout=WRITER_JOIN_TIMEOUT_S)
            self._thread = None
        self.enabled = False
        timeline = plan_timeline(self._dir)
        recorded = timeline.total_frames > 0
        size = sum(p.path.stat().st_size for p in (*timeline.user, *timeline.agent))
        return {"recorded": recorded, "duration_ms": timeline.duration_ms, "bytes": size}

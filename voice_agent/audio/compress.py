import asyncio
import contextlib
import logging
import os
import threading
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from voice_agent.audio.ffmpeg_tools import (
    CompressionCancelledError,
    CompressionError,
    FfmpegTools,
)
from voice_agent.audio.fsync import full_fsync
from voice_agent.audio.layout import (
    AUDIO_DIRNAME,
    OPUS_NAME,
    OPUS_TMP_NAME,
    has_wavs,
    read_index,
    wav_files,
    write_index,
)
from voice_agent.audio.mix import Timeline, plan_timeline, render_pcm
from voice_agent.audio.wav import FILE_MODE
from voice_agent.config.audio import COMPRESS_IDLE_POLL_S, OPUS_DURATION_TOLERANCE_MS
from voice_agent.storage.sessions import SessionStore, is_valid_session_id

logger = logging.getLogger(__name__)

HOLD_STATUSES = frozenset(("paused", "in_progress"))


class Tools(Protocol):
    def encode(
        self,
        out: Path,
        pcm: Any,
        cancel: threading.Event,
        should_wait: Callable[[], bool],
    ) -> None: ...

    def duration_ms(self, path: Path) -> int: ...

    def decodes(self, path: Path) -> bool: ...


def _fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        full_fsync(fd)
    finally:
        os.close(fd)


def _verify(tools: Tools, tmp: Path, timeline: Timeline) -> None:
    actual = tools.duration_ms(tmp)
    if abs(actual - timeline.duration_ms) > OPUS_DURATION_TOLERANCE_MS:
        raise CompressionError(
            f"duration check failed: expected {timeline.duration_ms} ms, got {actual} ms"
        )
    if not tools.decodes(tmp):
        raise CompressionError("encoded file does not decode cleanly")


def compress_audio_dir(
    audio_dir: Path,
    tools: Tools,
    cancel: threading.Event,
    should_wait: Callable[[], bool],
) -> dict[str, Any]:
    index = read_index(audio_dir)
    timeline = plan_timeline(audio_dir, index)
    if timeline.total_frames == 0:
        raise CompressionError("no audio samples to compress")
    tmp, final = audio_dir / OPUS_TMP_NAME, audio_dir / OPUS_NAME
    try:
        tools.encode(tmp, render_pcm(timeline, 0, timeline.total_frames), cancel, should_wait)
        _verify(tools, tmp, timeline)
        tmp.chmod(FILE_MODE)
        _fsync_path(tmp)
        os.replace(tmp, final)
        _fsync_path(audio_dir)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    index["compressed"] = True
    write_index(audio_dir, index)
    for path in wav_files(audio_dir):
        path.unlink(missing_ok=True)
    return {"duration_ms": timeline.duration_ms, "bytes": final.stat().st_size}


class AudioCompressor:
    def __init__(
        self,
        *,
        store: SessionStore,
        has_live_session: Callable[[], bool],
        tools: Tools | None = None,
        idle_poll_s: float = COMPRESS_IDLE_POLL_S,
    ) -> None:
        self._store = store
        self._has_live_session = has_live_session
        self._tools: Tools = tools if tools is not None else FfmpegTools()
        self._idle_poll_s = idle_poll_s
        self._queue: deque[str] = deque()
        self._current: str | None = None
        self._cancel = threading.Event()
        self._shutdown = False
        self._wakeup = asyncio.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._worker: asyncio.Task[None] | None = None
        self._cancelled_ids: set[str] = set()

    def is_active(self, session_id: str) -> bool:
        return self._current == session_id or session_id in self._queue

    async def wait_idle(self, timeout_s: float | None = None) -> None:
        await asyncio.wait_for(self._idle.wait(), timeout=timeout_s)

    def schedule(self, session_id: str) -> None:
        if self._shutdown or not is_valid_session_id(session_id) or self.is_active(session_id):
            return
        self._cancelled_ids.discard(session_id)
        self._queue.append(session_id)
        self._idle.clear()
        if self._worker is None or self._worker.done():
            self._worker = asyncio.create_task(self._run_loop())
        self._wakeup.set()

    async def resume_pending(self) -> int:
        found = await asyncio.to_thread(self._sessions_with_wavs)
        for session_id in found:
            if await asyncio.to_thread(self._store.read_status, session_id) in HOLD_STATUSES:
                continue
            await asyncio.to_thread(
                self._store.update_audio_block, session_id, {"compression": {"status": "pending"}}
            )
            self.schedule(session_id)
        return len(found)

    def _sessions_with_wavs(self) -> list[str]:
        root = self._store.sessions_dir
        if not root.is_dir():
            return []
        return sorted(
            entry.name
            for entry in root.iterdir()
            if is_valid_session_id(entry.name) and has_wavs(entry / AUDIO_DIRNAME)
        )

    async def request_recompress(self, session_id: str) -> bool:
        if not await asyncio.to_thread(has_wavs, self._audio_dir(session_id)):
            return False
        await asyncio.to_thread(
            self._store.update_audio_block, session_id, {"compression": {"status": "pending"}}
        )
        self.schedule(session_id)
        return True

    async def cancel_session(self, session_id: str) -> None:
        self._cancelled_ids.add(session_id)
        with contextlib.suppress(ValueError):
            self._queue.remove(session_id)
        while self._current == session_id:
            self._cancel.set()
            await asyncio.sleep(0.02)
        if not self._queue and self._current is None:
            self._idle.set()

    async def shutdown(self) -> None:
        self._shutdown = True
        self._queue.clear()
        self._cancel.set()
        self._wakeup.set()
        if self._worker is not None and not self._worker.done():
            try:
                await asyncio.wait_for(self._worker, timeout=10.0)
            except (TimeoutError, asyncio.CancelledError):
                self._worker.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._worker
        self._worker = None
        self._idle.set()

    def _audio_dir(self, session_id: str) -> Path:
        return self._store.sessions_dir / session_id / AUDIO_DIRNAME

    async def _run_loop(self) -> None:
        while not self._shutdown:
            if not self._queue:
                self._idle.set()
                self._wakeup.clear()
                await self._wakeup.wait()
                continue
            if self._has_live_session():
                self._wakeup.clear()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self._wakeup.wait(), timeout=self._idle_poll_s)
                continue
            session_id = self._queue.popleft()
            await self._run_one(session_id)
        self._idle.set()

    async def _run_one(self, session_id: str) -> None:
        self._current = session_id
        self._cancel.clear()
        try:
            await self._compress(session_id)
        except CompressionCancelledError:
            logger.info("audio compression cancelled for %s", session_id)
        except Exception as exc:
            logger.exception("audio compression failed for %s", session_id)
            if session_id not in self._cancelled_ids:
                failure = {"status": "failed", "error": str(exc)}
                await self._write(session_id, {"compression": failure})
        finally:
            self._current = None
            self._cancel.clear()
            if not self._queue:
                self._idle.set()

    async def _write(self, session_id: str, fields: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):
            await asyncio.to_thread(self._store.update_audio_block, session_id, fields)

    async def _compress(self, session_id: str) -> None:
        if session_id in self._cancelled_ids:
            return
        audio_dir = self._audio_dir(session_id)
        if not await asyncio.to_thread(has_wavs, audio_dir):
            return
        if await asyncio.to_thread(self._store.read_status, session_id) == "paused":
            return
        await self._write(session_id, {"compression": {"status": "running"}})
        result = await asyncio.to_thread(
            compress_audio_dir, audio_dir, self._tools, self._cancel, self._has_live_session
        )
        if session_id in self._cancelled_ids:
            return
        await self._write(
            session_id,
            {"recorded": True, "compression": {"status": "done"}, **result},
        )

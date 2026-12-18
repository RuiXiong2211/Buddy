import asyncio
import itertools
import logging
import os
import queue
import sys
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Any, ParamSpec, TypeVar

from voice_agent.models.qwen_cache import clear_mlx_cache

logger = logging.getLogger(__name__)

P = ParamSpec("P")
T = TypeVar("T")

STALL_ENV = "VOICE_AGENT_GPU_STALL_S"
STALL_GRACE_ENV = "VOICE_AGENT_GPU_STALL_GRACE_S"
DEFAULT_STALL_S = 20.0
DEFAULT_STALL_GRACE_S = 10.0
EXIT_GPU_STALL = 75
EXIT_GPU_OOM = 76
_OOM_MARKERS = ("out of memory", "outofmemory", "failed to allocate", "metal::malloc")


def read_stall_limit_s() -> float | None:
    raw = os.environ.get(STALL_ENV, "").strip()
    if not raw:
        return DEFAULT_STALL_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_STALL_S
    return value if value > 0 else None


def read_stall_grace_s() -> float:
    raw = os.environ.get(STALL_GRACE_ENV, "").strip()
    if not raw:
        return DEFAULT_STALL_GRACE_S
    try:
        value = float(raw)
    except ValueError:
        return DEFAULT_STALL_GRACE_S
    return value if value >= 0 else DEFAULT_STALL_GRACE_S


def default_label(fn: Callable[..., Any]) -> str:
    return getattr(fn, "__qualname__", None) or type(fn).__name__


def is_oom_error(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    if not isinstance(exc, RuntimeError):
        return False
    text = str(exc).lower()
    return any(marker in text for marker in _OOM_MARKERS)


PRIORITY_STT = 0
PRIORITY_NORMAL = 10
PRIORITY_PREFILL = 20
_PRIORITY_SHUTDOWN = sys.maxsize


@dataclass(slots=True)
class _Job:
    fn: Callable[..., Any]
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    loop: asyncio.AbstractEventLoop
    future: asyncio.Future[Any]
    priority: int = PRIORITY_NORMAL
    label: str = ""
    stall_limit_s: float | None = None
    long_job: bool = False


class GpuWorker:
    def __init__(
        self,
        *,
        name: str = "gpu-worker",
        stall_limit_s: float | None = None,
        stall_grace_s: float = DEFAULT_STALL_GRACE_S,
        exit_on_oom: bool = False,
        exit_fn: Callable[[int], None] = os._exit,
        clear_cache_fn: Callable[[], None] = clear_mlx_cache,
        clock: Callable[[], float] = time.monotonic,
        poll_s: float = 0.5,
    ) -> None:
        self._queue: queue.PriorityQueue[tuple[int, int, _Job | None]] = queue.PriorityQueue()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._closed = False
        self._current_job: _Job | None = None
        self._job_started = 0.0
        self._job_progress = 0.0
        self._stall_limit_s = stall_limit_s
        self._stall_grace_s = stall_grace_s
        self._stalled_job: _Job | None = None
        self._stall_deadline = 0.0
        self._exit_on_oom = exit_on_oom
        self._exit_fn = exit_fn
        self._clear_cache_fn = clear_cache_fn
        self._clock = clock
        self._stop_watchdog = threading.Event()
        self._thread_id: int | None = None
        self._started = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=name, daemon=True)
        self._thread.start()
        self._started.wait()
        if stall_limit_s is not None:
            threading.Thread(
                target=self._watchdog_loop, args=(poll_s,), name=f"{name}-watchdog", daemon=True
            ).start()

    @property
    def stall_limit_s(self) -> float | None:
        return self._stall_limit_s

    @property
    def thread_id(self) -> int | None:
        return self._thread_id

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def _loop(self) -> None:
        self._thread_id = threading.get_ident()
        self._started.set()
        while True:
            _priority, _seq, job = self._queue.get()
            if job is None:
                return
            if job.future.cancelled():
                continue
            with self._lock:
                self._current_job = job
                self._job_started = self._clock()
                self._job_progress = self._job_started
            try:
                result = job.fn(*job.args, **job.kwargs)
                self._resolve_result(job, result)
            except BaseException as exc:
                self._resolve_exception(job, exc)
                self._handle_oom(exc)
            finally:
                with self._lock:
                    self._current_job = None

    def _handle_oom(self, exc: BaseException) -> None:
        if not is_oom_error(exc):
            return
        logger.critical("gpu job ran out of memory: %r", exc)
        self._clear_cache_fn()
        if self._exit_on_oom:
            logger.critical("exiting with code %d so the service manager restarts us", EXIT_GPU_OOM)
            self._exit_fn(EXIT_GPU_OOM)

    def heartbeat(self) -> None:
        with self._lock:
            self._job_progress = self._clock()

    def _watchdog_loop(self, poll_s: float) -> None:
        while not self._stop_watchdog.wait(poll_s):
            self.check_stall()

    def _worker_stack(self) -> str:
        frame = sys._current_frames().get(self._thread_id or 0)
        if frame is None:
            return "unavailable"
        return "".join(traceback.format_stack(frame)).rstrip()

    def _describe(self, job: _Job, started: float, now: float) -> str:
        return (
            f"job={job.label} priority={job.priority} elapsed={now - started:.1f}s "
            f"queue_depth={self._queue.qsize()}\nworker stack:\n{self._worker_stack()}"
        )

    def check_stall(self) -> None:
        with self._lock:
            job = self._current_job
            started = self._job_started
            progress = self._job_progress
        now = self._clock()
        limit = self._stall_limit_s
        if job is not None and job.stall_limit_s is not None:
            limit = job.stall_limit_s
        if limit is None or job is None or job.long_job or now - progress < limit:
            self._stalled_job = None
            return
        if job is not self._stalled_job:
            self._stalled_job = job
            self._stall_deadline = now + self._stall_grace_s
            logger.critical(
                "gpu job stalled; waiting for it to recover: %s", self._describe(job, started, now)
            )
            return
        if now >= self._stall_deadline:
            logger.critical(
                "gpu job still stuck; exiting with code %d: %s",
                EXIT_GPU_STALL,
                self._describe(job, started, now),
            )
            self._exit_fn(EXIT_GPU_STALL)

    def _resolve_result(self, job: _Job, result: Any) -> None:
        try:
            if job.loop.is_closed():
                return
            job.loop.call_soon_threadsafe(self._set_result, job.future, result)
        except RuntimeError:
            return

    def _resolve_exception(self, job: _Job, exc: BaseException) -> None:
        try:
            if job.loop.is_closed():
                return
            job.loop.call_soon_threadsafe(self._set_exception, job.future, exc)
        except RuntimeError:
            return

    @staticmethod
    def _set_result(future: asyncio.Future[Any], result: Any) -> None:
        if not future.done():
            future.set_result(result)

    @staticmethod
    def _set_exception(future: asyncio.Future[Any], exc: BaseException) -> None:
        if not future.done():
            future.set_exception(exc)

    def _drain_pending_jobs(self) -> list[_Job]:
        drained: list[_Job] = []
        while True:
            try:
                _priority, _seq, job = self._queue.get_nowait()
            except queue.Empty:
                return drained
            if job is not None:
                drained.append(job)

    async def _submit(
        self,
        priority: int,
        long_job: bool,
        label: str | None,
        stall_limit_s: float | None,
        fn: Callable[..., T],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> T:
        loop = asyncio.get_running_loop()
        future: asyncio.Future[T] = loop.create_future()
        job = _Job(
            fn=fn,
            args=args,
            kwargs=kwargs,
            loop=loop,
            future=future,
            priority=priority,
            label=label or default_label(fn),
            stall_limit_s=stall_limit_s,
            long_job=long_job,
        )
        with self._lock:
            if self._closed:
                raise RuntimeError("gpu worker is closed")
            self._queue.put((priority, next(self._seq), job))
        return await future

    async def run_with_priority(
        self,
        priority: int,
        fn: Callable[P, T],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        return await self._submit(priority, False, None, None, fn, args, kwargs)

    async def run_job(
        self,
        priority: int,
        fn: Callable[[], T],
        *,
        label: str,
        stall_limit_s: float | None = None,
        long_job: bool = False,
    ) -> T:
        return await self._submit(priority, long_job, label, stall_limit_s, fn, (), {})

    async def run_long(
        self,
        priority: int,
        fn: Callable[P, T],
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> T:
        return await self._submit(priority, True, None, None, fn, args, kwargs)

    async def run(self, fn: Callable[P, T], *args: P.args, **kwargs: P.kwargs) -> T:
        return await self.run_with_priority(PRIORITY_NORMAL, fn, *args, **kwargs)

    def close(self, *, timeout: float = 5.0) -> None:
        self._stop_watchdog.set()
        with self._lock:
            if self._closed:
                return
            self._closed = True
            drained = self._drain_pending_jobs()
            self._queue.put((_PRIORITY_SHUTDOWN, next(self._seq), None))
        err = RuntimeError("gpu worker is closed")
        for job in drained:
            self._resolve_exception(job, err)
        self._thread.join(timeout=timeout)
        for job in self._drain_pending_jobs():
            self._resolve_exception(job, err)
        if self._thread.is_alive():
            with self._lock:
                current = self._current_job
            if current is not None:
                self._resolve_exception(current, err)

    def __enter__(self) -> "GpuWorker":
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

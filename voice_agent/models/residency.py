import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Literal

from voice_agent.analysis.jobs import get_available_memory_gb
from voice_agent.models.qwen_cache import read_mlx_memory_bytes
from voice_agent.models.qwen_vlm import free_mlx_memory
from voice_agent.storage.sessions import utc_iso
from voice_agent.storage.settings import (
    DEFAULT_IDLE_UNLOAD_S,
    is_valid_idle_unload_s,
    save_idle_unload_s,
)

logger = logging.getLogger(__name__)

ResidencyState = Literal["loaded", "unloaded", "loading", "unloading"]

_GB = float(1024**3)
_MB = float(1024**2)
MIN_LOAD_AVAILABLE_GB = 24.0
DEFAULT_IDLE_CHECK_INTERVAL_S = 5.0


class ResidencyConflictError(Exception):
    def __init__(self, code: str, message: str, *, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


class ModelResidency:
    def __init__(
        self,
        *,
        models_factory: Callable[[], Awaitable[Any]],
        set_models: Callable[[Any | None], None],
        set_ready: Callable[[bool, str], None],
        has_live_session: Callable[[], bool] = lambda: False,
        is_job_running: Callable[[], bool] = lambda: False,
        is_chat_busy: Callable[[], bool] = lambda: False,
        on_loaded: Callable[[], None] | None = None,
        available_memory_gb_fn: Callable[[], float] = get_available_memory_gb,
        min_load_available_gb: float = MIN_LOAD_AVAILABLE_GB,
        mlx_memory_fn: Callable[[], tuple[int, int]] = read_mlx_memory_bytes,
        free_memory_fn: Callable[[], None] = free_mlx_memory,
        idle_unload_s: int = DEFAULT_IDLE_UNLOAD_S,
        idle_unload_default_s: int = DEFAULT_IDLE_UNLOAD_S,
        clock: Callable[[], float] = time.monotonic,
        idle_check_interval_s: float = DEFAULT_IDLE_CHECK_INTERVAL_S,
        data_dir: Path | None = None,
    ) -> None:
        self._models_factory = models_factory
        self._set_models = set_models
        self._set_ready = set_ready
        self._has_live_session = has_live_session
        self._is_job_running = is_job_running
        self._is_chat_busy = is_chat_busy
        self._on_loaded = on_loaded
        self._available_memory_gb_fn = available_memory_gb_fn
        self._min_load_available_gb = min_load_available_gb
        self._mlx_memory_fn = mlx_memory_fn
        self._free_memory_fn = free_memory_fn
        self._idle_unload_s = max(0, int(idle_unload_s))
        self._idle_unload_default_s = max(0, int(idle_unload_default_s))
        self._clock = clock
        self._idle_check_interval_s = max(0.01, float(idle_check_interval_s))
        self._data_dir = data_dir

        self._lock = asyncio.Lock()
        self._state: ResidencyState = "unloaded"
        self._bundle: Any | None = None
        self._loaded_at: str | None = None
        self._loading_started_at: str | None = None
        self._last_activity_at: str | None = None
        self._last_activity_mono: float = self._clock()
        self._last_error: str | None = None
        self._load_count = 0
        self._unload_count = 0
        self._load_task: asyncio.Task[bool] | None = None
        self._idle_task: asyncio.Task[None] | None = None
        self._analysis_running = False
        self._shutdown = False

    @property
    def state(self) -> ResidencyState:
        return self._state

    @property
    def bundle(self) -> Any | None:
        return self._bundle

    @property
    def is_loaded(self) -> bool:
        return self._state == "loaded" and self._bundle is not None

    @property
    def idle_unload_s(self) -> int:
        return self._idle_unload_s

    @property
    def load_count(self) -> int:
        return self._load_count

    @property
    def unload_count(self) -> int:
        return self._unload_count

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def begin_analysis(self) -> None:
        self._analysis_running = True

    def end_analysis(self) -> None:
        self._analysis_running = False

    def busy_reason(self) -> str | None:
        if self._has_live_session():
            return "session_active"
        if self._analysis_running:
            return "analysis_running"
        if self._is_job_running() or self._is_chat_busy():
            return "job_running"
        return None

    def record_activity(self) -> None:
        self._last_activity_mono = self._clock()
        self._last_activity_at = utc_iso()

    def footprint_gb(self) -> float:
        if self._state != "loaded":
            return 0.0
        active, _cache = self._mlx_memory_fn()
        return round(max(0.0, active / _GB), 2)

    def unload_in_s(self) -> float | None:
        if self._state != "loaded" or self._idle_unload_s <= 0:
            return None
        if self.busy_reason() is not None:
            return None
        remaining = max(0.0, self._idle_unload_s - (self._clock() - self._last_activity_mono))
        return round(remaining, 1)

    def status(self) -> dict[str, Any]:
        return {
            "state": self._state,
            "idle_unload_s": self._idle_unload_s,
            "idle_unload_default_s": self._idle_unload_default_s,
            "loaded_at": self._loaded_at,
            "loading_started_at": self._loading_started_at,
            "last_activity_at": self._last_activity_at,
            "unload_in_s": self.unload_in_s(),
            "footprint_gb": self.footprint_gb(),
            "last_error": self._last_error,
            "busy_reason": self.busy_reason(),
            "load_count": self._load_count,
            "unload_count": self._unload_count,
        }

    def set_idle_unload_s(self, seconds: int) -> dict[str, Any]:
        if not is_valid_idle_unload_s(seconds):
            raise ValueError("invalid idle_unload_s")
        if self._data_dir is not None:
            save_idle_unload_s(self._data_dir, seconds)
        self._idle_unload_s = seconds
        self.record_activity()
        return self.status()

    def start_idle_monitor(self) -> None:
        if self._shutdown:
            return
        if self._idle_task is None or self._idle_task.done():
            self._idle_task = asyncio.create_task(self._idle_loop())

    async def stop_idle_monitor(self) -> None:
        task = self._idle_task
        self._idle_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _idle_loop(self) -> None:
        while not self._shutdown:
            await asyncio.sleep(self._idle_check_interval_s)
            if self._shutdown:
                return
            try:
                await self.check_idle()
            except Exception:
                logger.exception("idle model check failed")

    async def check_idle(self) -> bool:
        if self._shutdown or self._state != "loaded" or self._idle_unload_s <= 0:
            return False
        if self.busy_reason() is not None:
            self._last_activity_mono = self._clock()
            return False
        if self._clock() - self._last_activity_mono < self._idle_unload_s:
            return False
        try:
            await self.unload(check_busy=True)
            return True
        except ResidencyConflictError:
            return False

    async def _check_memory_guard(self) -> None:
        avail_gb = await asyncio.to_thread(self._available_memory_gb_fn)
        if avail_gb < self._min_load_available_gb:
            msg = (
                f"Available memory {avail_gb:.1f} GB is below "
                f"{self._min_load_available_gb:.0f} GB required to load models."
            )
            raise ResidencyConflictError(
                "insufficient_memory",
                msg,
                details={
                    "available_gb": round(avail_gb, 2),
                    "required_gb": round(self._min_load_available_gb, 2),
                },
            )

    async def _release_bundle_locked(self) -> None:
        before_active, before_cache = self._mlx_memory_fn()
        live = self._bundle
        self._bundle = None
        self._set_models(None)
        if live is not None:
            await asyncio.to_thread(live.close)
            del live
        await asyncio.to_thread(self._free_memory_fn)
        after_active, after_cache = self._mlx_memory_fn()
        self._unload_count += 1
        logger.info(
            "unloaded live models: mlx_active %.1f MB -> %.1f MB, mlx_cache %.1f MB -> %.1f MB",
            before_active / _MB,
            after_active / _MB,
            before_cache / _MB,
            after_cache / _MB,
        )

    async def load_now(
        self,
        *,
        force: bool = False,
        check_memory: bool = True,
        ready_on_fail_reason: str = "models_unloaded",
    ) -> bool:
        async with self._lock:
            if self._shutdown:
                return False
            if self._state == "loaded" and self._bundle is not None:
                return True
            if check_memory and not force:
                await self._check_memory_guard()
            self._state = "loading"
            self._loading_started_at = utc_iso()
            self._last_error = None
            self._set_ready(False, "models_loading")
            try:
                bundle = await self._models_factory()
            except BaseException as exc:
                self._bundle = None
                self._set_models(None)
                self._state = "unloaded"
                self._loaded_at = None
                self._loading_started_at = None
                self._last_error = str(exc) or type(exc).__name__
                self._set_ready(False, ready_on_fail_reason)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                logger.exception("failed to load live model bundle")
                return False
            if self._shutdown:
                await asyncio.to_thread(bundle.close)
                del bundle
                await asyncio.to_thread(self._free_memory_fn)
                self._state = "unloaded"
                self._loading_started_at = None
                return False
            self._bundle = bundle
            self._set_models(bundle)
            self._state = "loaded"
            self._loaded_at = utc_iso()
            self._loading_started_at = None
            self._last_error = None
            self._load_count += 1
            self.record_activity()
            self._set_ready(True, "ready")
            if self._on_loaded is not None:
                with contextlib.suppress(Exception):
                    self._on_loaded()
            return True

    async def request_load(self, *, force: bool = False) -> dict[str, Any]:
        if self._analysis_running:
            raise ResidencyConflictError(
                "job_running",
                "Cannot load models while image analysis is running. "
                "They will reload automatically when it finishes.",
            )
        if self._state == "loaded" and self._bundle is not None:
            return self.status()
        if self._load_task is not None and not self._load_task.done():
            return self.status()
        if not force:
            await self._check_memory_guard()
        if not self._lock.locked():
            self._state = "loading"
            self._loading_started_at = utc_iso()
            self._last_error = None
            self._set_ready(False, "models_loading")
        self._load_task = asyncio.create_task(self.load_now(force=True, check_memory=False))
        return self.status()

    async def wait_load(self) -> bool:
        task = self._load_task
        if task is None:
            return self.is_loaded
        return await task

    def _raise_if_busy(self) -> None:
        reason = self.busy_reason()
        if reason is None:
            return
        if reason == "analysis_running":
            raise ResidencyConflictError(
                "job_running",
                "Cannot unload models while image analysis is running.",
            )
        raise ResidencyConflictError(reason, f"Cannot unload models: {reason}.")

    async def unload(
        self,
        *,
        check_busy: bool = True,
        ready_reason: str = "models_unloaded",
    ) -> dict[str, Any]:
        if check_busy:
            self._raise_if_busy()
        task = self._load_task
        if task is not None and not task.done():
            with contextlib.suppress(Exception):
                await task
        async with self._lock:
            if check_busy:
                self._raise_if_busy()
            if self._state == "unloaded" and self._bundle is None:
                return self.status()
            self._state = "unloading"
            self._set_ready(False, "models_unloading")
            await self._release_bundle_locked()
            self._state = "unloaded"
            self._loaded_at = None
            self._set_ready(False, ready_reason)
            return self.status()

    async def unload_for_job(self) -> None:
        async with self._lock:
            if self._state == "unloaded" and self._bundle is None:
                return
            self._state = "unloading"
            await self._release_bundle_locked()
            self._state = "unloaded"
            self._loaded_at = None

    async def rebuild_after_job(self) -> bool:
        return await self.load_now(
            force=True,
            check_memory=False,
            ready_on_fail_reason="rebuild_failed",
        )

    async def shutdown(self) -> None:
        self._shutdown = True
        self._analysis_running = False
        await self.stop_idle_monitor()
        task = self._load_task
        self._load_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        async with self._lock:
            if self._bundle is not None:
                await self._release_bundle_locked()
            self._state = "unloaded"
            self._loaded_at = None
            self._loading_started_at = None

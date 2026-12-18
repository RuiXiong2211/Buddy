import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from voice_agent.analysis.jobs import (
    FIELD_BY_KIND,
    CloseableBundle,
    JobKey,
    JobKind,
    close_analyzer,
    execute_diagram_job,
    execute_image_review_job,
    execute_scoring_job,
    get_available_memory_gb,
)
from voice_agent.analysis.queue import AnalysisSettings, JobQueue, select_end_jobs
from voice_agent.config.analysis import (
    DIAGRAM_ANALYSIS_CONTEXT_TOKEN_BUDGET,
    DIAGRAM_ANALYSIS_MAX_TOKENS,
    DIAGRAM_ANALYSIS_MIN_AVAILABLE_GB,
    DIAGRAM_ANALYSIS_TIMEOUT_S,
    DIAGRAM_IMAGE_MAX_LONG_SIDE,
)
from voice_agent.config.modes import ModeConfig
from voice_agent.config.scoring import DEFAULT_SCORING_THINKING_TOKENS
from voice_agent.http.chat_api import ChatCoordinator
from voice_agent.models.protocols import DiagramAnalyzer
from voice_agent.models.qwen_vlm import free_mlx_memory
from voice_agent.storage.images import update_image_review
from voice_agent.storage.sessions import SessionStore

logger = logging.getLogger(__name__)


class AnalysisCoordinator:
    def __init__(
        self,
        *,
        store: SessionStore,
        chat_coordinator: ChatCoordinator,
        has_live_session: Callable[[], bool],
        get_models: Callable[[], CloseableBundle | None],
        set_models: Callable[[Any | None], None],
        set_ready: Callable[[bool, str], None],
        rebuild_models: Callable[[], Awaitable[Any]],
        analyzer_factory: Callable[[], Awaitable[DiagramAnalyzer]],
        get_available_memory_gb_fn: Callable[[], float] = get_available_memory_gb,
        modes: Mapping[str, ModeConfig] | None = None,
        timeout_s: float = DIAGRAM_ANALYSIS_TIMEOUT_S,
        min_available_gb: float = DIAGRAM_ANALYSIS_MIN_AVAILABLE_GB,
        max_tokens: int = DIAGRAM_ANALYSIS_MAX_TOKENS,
        max_long_side: int = DIAGRAM_IMAGE_MAX_LONG_SIDE,
        token_budget: int = DIAGRAM_ANALYSIS_CONTEXT_TOKEN_BUDGET,
        idle_poll_s: float = 0.05,
        residency: Any | None = None,
    ) -> None:
        self._store, self._chat, self._has_live_session = store, chat_coordinator, has_live_session
        self._get_models, self._set_models, self._set_ready = get_models, set_models, set_ready
        self._rebuild_models, self._analyzer_factory = rebuild_models, analyzer_factory
        self._get_available_memory_gb = get_available_memory_gb_fn
        self._residency = residency
        self._modes = modes or {}
        self._cfg = AnalysisSettings(
            timeout_s, min_available_gb, max_tokens, max_long_side, token_budget, idle_poll_s
        )
        self._jobs, self._current_job, self._is_analyzing, self._shutdown = (
            JobQueue(),
            None,
            False,
            False,
        )
        self._wakeup, self._idle_event = asyncio.Event(), asyncio.Event()
        self._idle_event.set()
        self._worker_task: asyncio.Task[None] | None = None
        self._job_task: asyncio.Task[None] | None = None
        self._trigger_tasks: set[asyncio.Task[bool]] = set()

    @property
    def is_analyzing(self) -> bool:
        return self._is_analyzing

    def is_busy(self) -> bool:
        return bool(self._is_analyzing or self._current_job is not None or self._jobs)

    @property
    def current_session_id(self) -> str | None:
        return None if self._current_job is None else self._current_job[0]

    @property
    def pending_session_ids(self) -> tuple[str, ...]:
        return self._jobs.pending_session_ids

    def is_session_active(
        self, session_id: str, *, kind: JobKind | None = None, image_id: str | None = None
    ) -> bool:
        if kind is None:
            return self.current_session_id == session_id or self._jobs.has_session(session_id)
        job: JobKey = (session_id, kind, image_id)
        return self._current_job == job or self._jobs.contains(job)

    def notify_idle(self) -> None:
        self._wakeup.set()

    def _ensure_worker(self) -> None:
        if not self._shutdown and (self._worker_task is None or self._worker_task.done()):
            self._worker_task = asyncio.create_task(self._worker_loop())

    def _enqueue_job(self, session_id: str, kind: JobKind, image_id: str | None = None) -> None:
        if not self._jobs.enqueue(session_id, kind, image_id, self._current_job):
            return
        self._idle_event.clear()
        self._ensure_worker()
        self._wakeup.set()

    def schedule_session_ended(self, session_id: str) -> None:
        if self._shutdown:
            return
        task = asyncio.create_task(self.on_session_ended(session_id))
        self._trigger_tasks.add(task)
        task.add_done_callback(self._trigger_tasks.discard)

    async def on_session_ended(self, session_id: str) -> bool:
        if self._shutdown:
            return False
        record = await asyncio.to_thread(self._store.get_session, session_id)
        if record is None or record.get("status") != "ended" or not record.get("ended_at"):
            return False
        has_png = await asyncio.to_thread(self._store.has_diagram_png, session_id)
        selected = select_end_jobs(record, has_png=has_png)
        for kind, needs_pending in selected:
            if needs_pending:
                await asyncio.to_thread(
                    self._store.update_session_fields,
                    session_id,
                    {FIELD_BY_KIND[kind]: {"status": "pending"}},
                )
            self._enqueue_job(session_id, kind)
        return bool(selected)

    async def enqueue_retry(self, session_id: str, *, kind: JobKind = "diagram") -> bool:
        if self._shutdown:
            return False
        field = FIELD_BY_KIND[kind]
        updated = await asyncio.to_thread(
            self._store.update_session_fields, session_id, {field: {"status": "pending"}}
        )
        if not updated:
            return False
        self._enqueue_job(session_id, kind)
        return True

    async def enqueue_image_review(self, session_id: str, image_id: str) -> bool:
        if self._shutdown:
            return False
        updated = await asyncio.to_thread(
            update_image_review,
            self._store,
            session_id,
            image_id,
            {"status": "pending", "error": None},
        )
        if not updated:
            return False
        self._enqueue_job(session_id, "image_review", image_id)
        return True

    def on_session_deleted(self, session_id: str) -> None:
        self._jobs.mark_session_deleted(session_id)
        if not self.is_busy():
            self._idle_event.set()

    def on_image_review_deleted(self, session_id: str, image_id: str) -> None:
        self._jobs.mark_image_deleted(session_id, image_id)
        if not self.is_busy():
            self._idle_event.set()

    def cancel_current_job(self) -> None:
        if self._job_task is not None and not self._job_task.done():
            self._job_task.cancel()

    async def wait_idle(self, timeout_s: float | None = None) -> None:
        if timeout_s is None:
            await self._idle_event.wait()
            return
        await asyncio.wait_for(self._idle_event.wait(), timeout=timeout_s)

    async def shutdown(self) -> None:
        self._shutdown = True
        self._jobs.clear()
        for task in list(self._trigger_tasks):
            task.cancel()
        self._trigger_tasks.clear()
        self._wakeup.set()
        self.cancel_current_job()
        if self._worker_task is not None and not self._worker_task.done():
            try:
                await asyncio.wait_for(self._worker_task, timeout=5.0)
            except (TimeoutError, asyncio.CancelledError):
                self._worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._worker_task
        self._worker_task = None
        self._job_task = None
        self._current_job = None
        self._is_analyzing = False
        self._idle_event.set()

    async def _acquire_idle_slot(self) -> asyncio.Event | None:
        while not self._shutdown:
            models_ok = self._residency is None or self._residency.is_loaded
            if models_ok and not self._has_live_session():
                cancel_ev = asyncio.Event()
                if self._chat.try_acquire(cancel_ev):
                    if not self._has_live_session() and (
                        self._residency is None or self._residency.is_loaded
                    ):
                        return cancel_ev
                    self._chat.release(cancel_ev)
            self._wakeup.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wakeup.wait(), timeout=self._cfg.idle_poll_s)
        return None

    async def _write_status_if_alive(
        self, session_id: str, field: str, payload: dict[str, Any]
    ) -> None:
        if self._jobs.is_deleted(session_id) or not await asyncio.to_thread(
            self._store.session_exists, session_id
        ):
            return
        with contextlib.suppress(Exception):
            await asyncio.to_thread(self._store.update_session_fields, session_id, {field: payload})

    async def _write_image_status_if_alive(
        self, session_id: str, image_id: str, payload: dict[str, Any]
    ) -> None:
        if self._jobs.is_deleted(session_id, image_id):
            return
        with contextlib.suppress(Exception):
            await asyncio.to_thread(update_image_review, self._store, session_id, image_id, payload)

    async def _unload_live_models(self) -> None:
        if self._residency is not None:
            await self._residency.unload_for_job()
            return
        live = self._get_models()
        self._set_models(None)
        if live is not None:
            await asyncio.to_thread(live.close)
            del live
        await asyncio.to_thread(free_mlx_memory)

    async def _rebuild_live_models(self) -> None:
        if self._residency is not None:
            await self._residency.rebuild_after_job()
            return
        try:
            rebuilt = await self._rebuild_models()
        except Exception:
            logger.exception("failed to rebuild live model bundle after VLM job")
            self._set_models(None)
            self._set_ready(False, "rebuild_failed")
            return
        self._set_models(rebuilt)
        self._set_ready(True, "ready")

    def _thinking_cap_for(self, kind: JobKind) -> int:
        cfg = self._modes.get("system_design" if kind == "scorecard" else "toastmasters")
        return cfg.final_max_thinking_tokens if cfg is not None else DEFAULT_SCORING_THINKING_TOKENS

    async def _run_vlm_job(self, session_id: str, image_id: str | None) -> None:
        analyzer_holder: list[DiagramAnalyzer | None] = [None]
        unloaded = False
        if self._residency is not None:
            self._residency.begin_analysis()
        try:
            if image_id is None:
                await self._write_status_if_alive(
                    session_id, "diagram_analysis", {"status": "running"}
                )
            else:
                await self._write_image_status_if_alive(
                    session_id, image_id, {"status": "running", "error": None}
                )
            unloaded = True
            await self._unload_live_models()
            kw: dict[str, Any] = {
                "session_id": session_id,
                "store": self._store,
                "analyzer_factory": self._analyzer_factory,
                "analyzer_holder": analyzer_holder,
                "get_available_memory_gb": self._get_available_memory_gb,
                "min_available_gb": self._cfg.min_available_gb,
                "max_long_side": self._cfg.max_long_side,
                "max_tokens": self._cfg.max_tokens,
                "token_budget": self._cfg.token_budget,
                "timeout_s": self._cfg.timeout_s,
                "is_shutdown": lambda: self._shutdown,
            }
            coro = (
                execute_diagram_job(**kw, write_status=self._write_status_if_alive)
                if image_id is None
                else execute_image_review_job(
                    **kw, image_id=image_id, write_image_status=self._write_image_status_if_alive
                )
            )
            self._job_task = asyncio.create_task(coro)
            with contextlib.suppress(asyncio.CancelledError):
                await self._job_task
        finally:
            self._job_task = None
            analyzer, analyzer_holder[0] = analyzer_holder[0], None
            if analyzer is not None:
                await asyncio.to_thread(close_analyzer, analyzer)
            try:
                if unloaded and not self._shutdown:
                    await self._rebuild_live_models()
                elif not self._shutdown and self._get_models() is not None:
                    self._set_ready(True, "ready")
            finally:
                if self._residency is not None:
                    self._residency.end_analysis()

    async def _run_scoring_job(
        self, session_id: str, kind: JobKind, cancel_ev: asyncio.Event
    ) -> None:
        field = FIELD_BY_KIND[kind]
        try:
            await self._write_status_if_alive(session_id, field, {"status": "running"})
            models = self._get_models()
            llm = getattr(models, "llm", None) if models is not None else None
            self._job_task = asyncio.create_task(
                execute_scoring_job(
                    session_id=session_id,
                    kind=kind,
                    store=self._store,
                    llm=llm,
                    max_thinking_tokens=self._thinking_cap_for(kind),
                    token_budget=self._cfg.token_budget,
                    timeout_s=self._cfg.timeout_s,
                    cancel_event=cancel_ev,
                    is_shutdown=lambda: self._shutdown,
                    write_status=self._write_status_if_alive,
                )
            )
            with contextlib.suppress(asyncio.CancelledError):
                await self._job_task
        finally:
            self._job_task = None
            if not self._shutdown and self._get_models() is not None:
                self._set_ready(True, "ready")

    async def _run_job(self, job: JobKey, cancel_ev: asyncio.Event) -> None:
        session_id, kind, image_id = job
        self._current_job = job
        self._is_analyzing = True
        self._set_ready(False, "analyzing" if kind in ("diagram", "image_review") else "scoring")
        dispatched = False
        try:
            if self._jobs.is_deleted(session_id, image_id):
                return
            if not await asyncio.to_thread(self._store.session_exists, session_id):
                return
            dispatched = True
            if kind in ("diagram", "image_review"):
                await self._run_vlm_job(session_id, image_id)
            else:
                await self._run_scoring_job(session_id, kind, cancel_ev)
        finally:
            self._chat.release(cancel_ev)
            if self._residency is not None:
                self._residency.record_activity()
            if not dispatched and not self._shutdown and self._get_models() is not None:
                self._set_ready(True, "ready")
            self._is_analyzing = False
            self._current_job = None

    async def _worker_loop(self) -> None:
        try:
            while not self._shutdown:
                if not self._jobs:
                    self._idle_event.set()
                    self._wakeup.clear()
                    await self._wakeup.wait()
                    continue
                cancel_ev = await self._acquire_idle_slot()
                if cancel_ev is None:
                    return
                job = self._jobs.pop()
                if job is None or self._jobs.is_deleted(job[0], job[2]):
                    self._chat.release(cancel_ev)
                    continue
                await self._run_job(job, cancel_ev)
        except asyncio.CancelledError:
            return
        finally:
            if not self.is_busy():
                self._idle_event.set()

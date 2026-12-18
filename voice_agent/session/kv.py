import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from voice_agent.models.protocols import LLM
from voice_agent.session.conversation import (
    Conversation,
)
from voice_agent.session.conversation import (
    render_history as render_history,
)
from voice_agent.session.conversation import (
    render_message as render_message,
)
from voice_agent.session.conversation import (
    render_messages as render_messages,
)

logger = logging.getLogger(__name__)


class KvManager:
    def __init__(
        self,
        *,
        llm: LLM,
        conversation: Conversation,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        self._llm = llm
        self._conversation = conversation
        self._emit = emit
        self._belief: str | None = None
        self._pending_task: asyncio.Task[bool] | None = None
        self._pending_cancel: asyncio.Event | None = None
        self._pending_tasks: set[asyncio.Task[bool]] = set()

    @property
    def belief(self) -> str | None:
        return self._belief

    @property
    def has_pending(self) -> bool:
        return any(not task.done() for task in self._pending_tasks)

    def invalidate(self) -> None:
        self._belief = None

    async def _emit_error(self, code: str, message: str) -> None:
        await self._emit({"type": "error", "code": code, "message": message, "recoverable": True})

    def _track_pending(self, task: asyncio.Task[bool], cancel: asyncio.Event) -> None:
        self._pending_tasks.add(task)
        self._pending_task = task
        self._pending_cancel = cancel

        def _on_done(done_task: asyncio.Task[bool]) -> None:
            self._pending_tasks.discard(done_task)
            if self._pending_task is done_task:
                self._pending_task = None
                self._pending_cancel = None
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    logger.error("background KV task failed", exc_info=exc)

        task.add_done_callback(_on_done)

    async def await_pending(self, cancel_event: asyncio.Event | None = None) -> bool:
        while True:
            task = self._pending_task
            if task is None:
                return cancel_event is None or not cancel_event.is_set()
            if task.done():
                if self._pending_task is task:
                    self._pending_task = None
                    self._pending_cancel = None
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                continue
            if cancel_event is None:
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                continue
            if cancel_event.is_set():
                return False
            cancel_task = asyncio.create_task(cancel_event.wait())
            try:
                await asyncio.wait((task, cancel_task), return_when=asyncio.FIRST_COMPLETED)
            finally:
                if not cancel_task.done():
                    cancel_task.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await cancel_task
            if not task.done():
                return False
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def cancel_pending(self) -> None:
        if self._pending_cancel is not None:
            self._pending_cancel.set()
        tasks = list(self._pending_tasks)
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.wait(tasks)
        self._pending_tasks.clear()
        self._pending_task = None
        self._pending_cancel = None

    async def restore(self, ckpt: Any, ckpt_belief: str) -> bool:
        new_belief: str | None = None
        self._belief = None
        try:
            await self._llm.restore(ckpt)
            new_belief = ckpt_belief
            return True
        except Exception as exc:
            logger.exception("KV checkpoint restore failed")
            await self._emit_error("kv_restore_failed", str(exc))
            return False
        finally:
            self._belief = new_belief

    async def ensure_synced(
        self,
        cancel_event: asyncio.Event | None = None,
        *,
        target: str | None = None,
    ) -> bool:
        target_text = self._conversation.rendered() if target is None else target
        if self._belief == target_text:
            return cancel_event is None or not cancel_event.is_set()
        if cancel_event is not None and cancel_event.is_set():
            return False
        belief = self._belief
        if belief is not None and target_text.startswith(belief):
            is_prefix = True
            suffix = target_text[len(belief) :]
        else:
            is_prefix = False
            suffix = target_text
        new_belief: str | None = None
        self._belief = None
        try:
            if not is_prefix:
                await self._llm.reset()
                if cancel_event is not None and cancel_event.is_set():
                    return False
            await self._llm.prefill(suffix, cancel_event=cancel_event)
            if cancel_event is not None and cancel_event.is_set():
                return False
            new_belief = target_text
            return True
        finally:
            self._belief = new_belief

    async def ensure_synced_safe(
        self,
        *,
        cancel_event: asyncio.Event | None = None,
        error_code: str = "llm_error",
    ) -> bool:
        try:
            return await self.ensure_synced(cancel_event=cancel_event)
        except Exception as exc:
            logger.exception("KV sync failed")
            self._belief = None
            await self._emit_error(error_code, str(exc))
            return False

    async def prepare_checkpoint(
        self,
        *,
        cancel_event: asyncio.Event | None = None,
        target: str | None = None,
    ) -> tuple[bool, Any, str | None]:
        if not await self.ensure_synced(cancel_event=cancel_event, target=target):
            return False, None, None
        if cancel_event is not None and cancel_event.is_set():
            return False, None, None
        ckpt_belief = self._belief
        if ckpt_belief is None:
            return False, None, None
        ckpt = await self._llm.checkpoint()
        if cancel_event is not None and cancel_event.is_set():
            return False, None, None
        return True, ckpt, ckpt_belief

    async def sync_after_turn(
        self,
        ckpt: Any,
        ckpt_belief: str,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        restored = await self.restore(ckpt, ckpt_belief)
        if cancel_event is not None and cancel_event.is_set():
            return
        ok = await self.ensure_synced_safe(cancel_event=cancel_event)
        if not ok and restored and not (cancel_event is not None and cancel_event.is_set()):
            await self.ensure_synced_safe(cancel_event=cancel_event)

    async def _run_background_restore(
        self, ckpt: Any, ckpt_belief: str, cancel: asyncio.Event
    ) -> bool:
        try:
            ok = await self.restore(ckpt, ckpt_belief)
            if cancel.is_set():
                return False
            if not ok or self._belief != self._conversation.rendered():
                return await self.ensure_synced_safe(
                    cancel_event=cancel, error_code="kv_rebuild_failed"
                )
            return True
        except asyncio.CancelledError:
            self._belief = None
            raise

    async def _run_background_rebuild(
        self,
        prev: asyncio.Task[bool] | None,
        cancel: asyncio.Event,
        error_code: str = "kv_rebuild_failed",
        before_prefill: Callable[[asyncio.Event], Awaitable[None]] | None = None,
    ) -> bool:
        try:
            if prev is not None and not prev.done():
                await asyncio.wait((prev,))
            if cancel.is_set():
                return False
            if before_prefill is not None:
                await before_prefill(cancel)
                if cancel.is_set():
                    return False
            return await self.ensure_synced_safe(cancel_event=cancel, error_code=error_code)
        except asyncio.CancelledError:
            self._belief = None
            raise

    async def schedule_background_rebuild(
        self,
        error_code: str = "kv_rebuild_failed",
        *,
        before_prefill: Callable[[asyncio.Event], Awaitable[None]] | None = None,
    ) -> asyncio.Task[bool]:
        prev = self._pending_task
        cancel = asyncio.Event()
        task = asyncio.create_task(
            self._run_background_rebuild(prev, cancel, error_code, before_prefill)
        )
        self._track_pending(task, cancel)
        await asyncio.sleep(0)
        return task

    async def recover_after_failure(self, ckpt: Any, ckpt_belief: str, *, background: bool) -> None:
        if background:
            cancel = asyncio.Event()
            task = asyncio.create_task(self._run_background_restore(ckpt, ckpt_belief, cancel))
            self._track_pending(task, cancel)
            await asyncio.sleep(0)
            return
        ok = await self.restore(ckpt, ckpt_belief)
        if not ok or self._belief != self._conversation.rendered():
            await self.schedule_background_rebuild()

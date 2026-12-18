import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from voice_agent.models.protocols import LLM
from voice_agent.session.rehydrate import (
    LIVE_CONTEXT_TOKEN_CAP,
    SUMMARY_PREFIX,
    SUMMARY_RESERVE_TOKENS,
    history_start_for_cap,
    history_start_for_summary,
    history_tokens,
    is_summary_sufficient,
)
from voice_agent.storage.sessions import utc_iso

logger = logging.getLogger(__name__)

SUMMARY_MAX_TOKENS = 400
SUMMARY_TIMEOUT_S = 15.0
DEFAULT_SUMMARY_MODEL_ID = "mlx-community/Qwen3.6-35B-A3B-4bit"

SUMMARY_SYSTEM_PROMPT = (
    "Summarise the conversation turns into one faithful, compact paragraph in the third person. "
    "Preserve facts the user stated, including numbers, decisions, constraints, requirements, "
    "and any mentions of diagrams or notes. Do not invent or assume anything not stated."
)


@dataclass(frozen=True, slots=True)
class ContextSummary:
    through_turn: int
    text: str
    model: str
    updated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "through_turn": self.through_turn,
            "text": self.text,
            "model": self.model,
            "updated_at": self.updated_at,
        }


def parse_context_summary(raw: Any) -> ContextSummary | None:
    if not isinstance(raw, Mapping):
        return None
    through_turn = raw.get("through_turn")
    text = raw.get("text")
    model = raw.get("model")
    updated_at = raw.get("updated_at")
    if (
        not isinstance(through_turn, int)
        or isinstance(through_turn, bool)
        or through_turn <= 0
        or not isinstance(text, str)
        or not text.strip()
        or not isinstance(model, str)
        or not isinstance(updated_at, str)
    ):
        return None
    return ContextSummary(
        through_turn=through_turn,
        text=text.strip(),
        model=model,
        updated_at=updated_at,
    )


def format_summary_block(text: str) -> str:
    return f"{SUMMARY_PREFIX}{text.strip()}"


def _format_turns_for_summary(turns: Sequence[Mapping[str, Any]]) -> str:
    lines: list[str] = []
    for turn in turns:
        text = str(turn.get("text", "")).strip()
        if not text:
            continue
        label = "User" if turn.get("speaker") == "user" else "Assistant"
        lines.append(f"{label}: {text}")
    return "\n".join(lines)


def build_summary_messages(
    turns: Sequence[Mapping[str, Any]],
    previous_summary: str | None = None,
) -> list[dict[str, str]]:
    formatted = _format_turns_for_summary(turns)
    prev = (previous_summary or "").strip()
    if prev:
        user_content = f"Previous summary:\n{prev}\n\nAdditional turns to fold in:\n{formatted}"
    else:
        user_content = f"Turns to summarise:\n{formatted}"
    return [
        {"role": "system", "content": SUMMARY_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


async def _collect_summary_text(
    llm: LLM,
    messages: Sequence[Mapping[str, str]],
    *,
    max_tokens: int,
    cancel_event: asyncio.Event,
) -> str:
    parts: list[str] = []
    stream = llm.chat_stream(
        messages,
        thinking=False,
        max_thinking_tokens=0,
        max_tokens=max_tokens,
        cancel_event=cancel_event,
    )
    try:
        async for delta in stream:
            if cancel_event.is_set():
                return ""
            if delta.kind == "answer" and delta.text:
                parts.append(delta.text)
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            with contextlib.suppress(Exception):
                res = aclose()
                if asyncio.iscoroutine(res):
                    await res
    return " ".join("".join(parts).split())


async def summarize_turns(
    llm: LLM,
    turns: Sequence[Mapping[str, Any]],
    *,
    through_turn: int,
    previous_summary: str | None = None,
    cancel_event: asyncio.Event | None = None,
    max_tokens: int = SUMMARY_MAX_TOKENS,
    timeout_s: float = SUMMARY_TIMEOUT_S,
    now_utc: Callable[[], datetime] | None = None,
    log_failure: bool = True,
) -> ContextSummary | None:
    if through_turn <= 0:
        return None
    formatted = _format_turns_for_summary(turns)
    if not formatted:
        return None
    ev = cancel_event if cancel_event is not None else asyncio.Event()
    if ev.is_set():
        return None
    messages = build_summary_messages(turns, previous_summary=previous_summary)
    try:
        text = await asyncio.wait_for(
            _collect_summary_text(llm, messages, max_tokens=max_tokens, cancel_event=ev),
            timeout=timeout_s,
        )
    except asyncio.CancelledError:
        ev.set()
        raise
    except TimeoutError:
        ev.set()
        if log_failure:
            logger.warning(
                "rolling summary timed out after %.1fs; falling back to trimming", timeout_s
            )
        return None
    except Exception as exc:
        ev.set()
        if log_failure:
            logger.warning("rolling summary failed (%s); falling back to trimming", exc)
        return None
    if ev.is_set():
        return None
    if not text:
        if log_failure:
            logger.warning("rolling summary returned empty text; falling back to trimming")
        return None
    model_name = str(getattr(llm, "model_name", DEFAULT_SUMMARY_MODEL_ID))
    updated_at = utc_iso(now_utc()) if now_utc is not None else utc_iso()
    return ContextSummary(
        through_turn=through_turn,
        text=text,
        model=model_name,
        updated_at=updated_at,
    )


class SummaryManager:
    def __init__(
        self,
        *,
        llm: LLM,
        conversation: Any,
        kv: Any,
        token_cap: int = LIVE_CONTEXT_TOKEN_CAP,
        timeout_s: float = SUMMARY_TIMEOUT_S,
        max_tokens: int = SUMMARY_MAX_TOKENS,
        summary_budget: int = SUMMARY_RESERVE_TOKENS,
        on_persist: Callable[[ContextSummary], Awaitable[None]] | None = None,
    ) -> None:
        self._llm = llm
        self._conversation = conversation
        self._kv = kv
        self._token_cap = token_cap
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._summary_budget = summary_budget
        self._on_persist = on_persist
        self._task: asyncio.Task[None] | None = None
        self._cancel: asyncio.Event | None = None
        self._pending_summary: ContextSummary | None = None
        self._pending_failure_start: int | None = None
        self._logged_failure = False
        self._last_failed_turn_count = -1

    @property
    def has_pending(self) -> bool:
        return self._task is not None and not self._task.done()

    def _plan_live_summary(self) -> tuple[list[dict[str, Any]], str | None, int, int] | None:
        turns = self._conversation.utterance_dicts()
        if not turns or len(turns) == self._last_failed_turn_count:
            return None
        base_prompt = self._conversation.base_system_prompt
        existing = self._conversation.context_summary
        if existing is None:
            if history_tokens(base_prompt, turns) <= self._token_cap:
                return None
        elif is_summary_sufficient(
            base_prompt, turns, existing.through_turn, existing.text, self._token_cap
        ):
            return None
        target = history_start_for_summary(
            base_prompt, turns, self._token_cap, summary_budget=self._summary_budget
        )
        fallback = history_start_for_cap(base_prompt, turns, self._token_cap)
        if existing is not None and target <= existing.through_turn:
            target = min(len(turns), existing.through_turn + 1)
        if target <= 0:
            return None
        if existing is not None and existing.through_turn < target:
            slice_turns = turns[existing.through_turn : target]
            prev_text: str | None = existing.text
        else:
            slice_turns = turns[:target]
            prev_text = None
        if not slice_turns:
            return None
        return slice_turns, prev_text, target, max(1, fallback)

    def maybe_schedule(self, *, can_run: bool) -> bool:
        if not can_run or self.has_pending or self._pending_summary is not None:
            return False
        plan = self._plan_live_summary()
        if plan is None:
            return False
        slice_turns, prev_text, target, fallback = plan
        turn_count = len(self._conversation.utterances)
        cancel = asyncio.Event()

        async def _run() -> None:
            try:
                result = await summarize_turns(
                    self._llm,
                    slice_turns,
                    through_turn=target,
                    previous_summary=prev_text,
                    cancel_event=cancel,
                    max_tokens=self._max_tokens,
                    timeout_s=self._timeout_s,
                    log_failure=not self._logged_failure,
                )
            except asyncio.CancelledError:
                cancel.set()
                return
            if cancel.is_set():
                return
            if result is not None:
                self._pending_summary = result
                self._pending_failure_start = None
                self._logged_failure = False
                self._last_failed_turn_count = -1
                return
            self._logged_failure = True
            self._last_failed_turn_count = turn_count
            self._pending_failure_start = fallback

        task = asyncio.create_task(_run())
        self._task = task
        self._cancel = cancel

        def _done(done_task: asyncio.Task[None]) -> None:
            if self._task is done_task:
                self._task = None
                self._cancel = None
            if not done_task.cancelled():
                exc = done_task.exception()
                if exc is not None:
                    logger.error("background summary task failed", exc_info=exc)

        task.add_done_callback(_done)
        return True

    def cancel(self) -> None:
        if self._cancel is not None:
            self._cancel.set()
        if self._task is not None and not self._task.done():
            self._task.cancel()

    async def cancel_and_wait(self) -> None:
        task = self._task
        self.cancel()
        if task is not None and not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._task = None
        self._cancel = None

    async def await_pending(self) -> None:
        task = self._task
        if task is not None and not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await task

    def apply_summary_now(self, summary: ContextSummary) -> bool:
        if self._conversation.apply_summary(summary):
            self._kv.invalidate()
            return True
        return False

    def apply_trim_fallback_now(self, history_start: int) -> bool:
        if self._conversation.apply_trim_fallback(history_start):
            self._kv.invalidate()
            return True
        return False

    def maybe_schedule_idle(
        self, *, is_listening: bool, shutting_down: bool, pending_speech: bool, live_turn_count: int
    ) -> bool:
        return self.maybe_schedule(
            can_run=is_listening
            and not shutting_down
            and not pending_speech
            and live_turn_count <= 1
        )

    async def apply_pending(self) -> bool:
        if self._pending_summary is not None:
            summary, self._pending_summary = self._pending_summary, None
            self._pending_failure_start = None
            if self._conversation.apply_summary(summary):
                self._kv.invalidate()
                if self._on_persist is not None:
                    with contextlib.suppress(Exception):
                        await self._on_persist(summary)
                return True
            return False
        if self._pending_failure_start is not None:
            fallback, self._pending_failure_start = self._pending_failure_start, None
            if self._conversation.apply_trim_fallback(fallback):
                self._kv.invalidate()
                return True
        return False

import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import anyio
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from voice_agent.chat.prompt import build_chat_prompt
from voice_agent.config.chat import (
    CHAT_CONTEXT_TOKEN_BUDGET,
    CHAT_KEEPALIVE_INTERVAL_S,
    CHAT_MAX_MESSAGE_CHARS,
    DEFAULT_CHAT_ANSWER_TOKENS,
    DEFAULT_CHAT_THINKING_TOKENS,
)
from voice_agent.config.modes import ModeConfig
from voice_agent.http.models_api import not_ready_payload
from voice_agent.models.protocols import LLM, ChatDelta
from voice_agent.storage.chat import (
    append_chat_messages,
    clear_chat_thread,
    get_chat_thread,
    make_chat_message,
)
from voice_agent.storage.sessions import (
    SessionNotFoundError,
    SessionStore,
    is_valid_session_id,
)

logger = logging.getLogger(__name__)

_DONE_SENTINEL = object()


class ChatCoordinator:
    def __init__(self) -> None:
        self._active_cancel: asyncio.Event | None = None

    @property
    def is_busy(self) -> bool:
        return self._active_cancel is not None

    def try_acquire(self, cancel_event: asyncio.Event) -> bool:
        if self._active_cancel is not None:
            return False
        self._active_cancel = cancel_event
        return True

    def release(self, cancel_event: asyncio.Event) -> None:
        if self._active_cancel is cancel_event:
            self._active_cancel = None

    def cancel_active(self) -> None:
        if self._active_cancel is not None:
            self._active_cancel.set()


def _sse_event(event: str, payload: Mapping[str, Any]) -> str:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {data}\n\n"


def _validate_id(session_id: str) -> JSONResponse | None:
    if not is_valid_session_id(session_id):
        return JSONResponse({"detail": "invalid session id"}, status_code=400)
    return None


def _invalid(message: str) -> JSONResponse:
    return JSONResponse({"code": "invalid_request", "message": message}, status_code=422)


def _parse_chat_body(raw_body: bytes) -> tuple[str, bool] | JSONResponse:
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return _invalid("Request body must be valid JSON.")
    if not isinstance(payload, dict):
        return _invalid("Request body must be a JSON object.")
    message = payload.get("message")
    if not isinstance(message, str):
        return _invalid("message must be a string.")
    stripped = message.strip()
    if not stripped or len(stripped) > CHAT_MAX_MESSAGE_CHARS:
        return _invalid(f"message must be between 1 and {CHAT_MAX_MESSAGE_CHARS} characters.")
    thinking = payload.get("thinking", True)
    if not isinstance(thinking, bool):
        return _invalid("thinking must be a boolean.")
    return stripped, thinking


@dataclass
class _ChatReply:
    user_message: str
    message_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    thinking_parts: list[str] = field(default_factory=list)
    answer_parts: list[str] = field(default_factory=list)
    thinking_start_s: float | None = None
    thinking_ms: int | None = None
    completed: bool = False
    errored: bool = False

    def add(self, delta: ChatDelta) -> None:
        if delta.kind == "thinking":
            if self.thinking_start_s is None:
                self.thinking_start_s = time.monotonic()
            self.thinking_parts.append(delta.text)
            return
        self.stop_thinking_clock()
        self.answer_parts.append(delta.text)

    def stop_thinking_clock(self) -> None:
        if self.thinking_start_s is not None and self.thinking_ms is None:
            self.thinking_ms = max(0, int((time.monotonic() - self.thinking_start_s) * 1000))

    @property
    def has_content(self) -> bool:
        return bool(self.thinking_parts or self.answer_parts)

    def messages(self, *, truncated: bool) -> list[dict[str, Any]]:
        self.stop_thinking_clock()
        return [
            make_chat_message(role="user", content=self.user_message),
            make_chat_message(
                role="assistant",
                content="".join(self.answer_parts),
                thinking="".join(self.thinking_parts) or None,
                thinking_ms=self.thinking_ms,
                truncated=truncated,
                message_id=self.message_id,
            ),
        ]


def _error(status_code: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"code": code, "message": message}, status_code=status_code)


def _start_producer(
    make_deltas: Callable[[], AsyncIterator[ChatDelta]],
) -> tuple[asyncio.Task[None], asyncio.Queue[object]]:
    queue: asyncio.Queue[object] = asyncio.Queue()

    async def produce() -> None:
        try:
            async for delta in make_deltas():
                await queue.put(delta)
        except BaseException as exc:
            await queue.put(exc)
        finally:
            await queue.put(_DONE_SENTINEL)

    return asyncio.create_task(produce()), queue


async def _watch_disconnect(request: Request, cancel_event: asyncio.Event) -> None:
    while not cancel_event.is_set():
        try:
            if await request.is_disconnected():
                cancel_event.set()
                return
        except Exception:
            return
        await asyncio.sleep(0.05)


async def _relay(
    queue: asyncio.Queue[object],
    reply: _ChatReply,
    cancel_event: asyncio.Event,
    keepalive_interval_s: float,
) -> AsyncIterator[str]:
    while True:
        try:
            item = await asyncio.wait_for(queue.get(), timeout=keepalive_interval_s)
        except TimeoutError:
            if cancel_event.is_set():
                return
            yield ": keepalive\n\n"
            continue
        if item is _DONE_SENTINEL:
            reply.completed = not cancel_event.is_set()
            return
        if isinstance(item, BaseException):
            reply.errored = True
            if not cancel_event.is_set():
                logger.exception("chat generation failed: %s", item)
                yield _sse_event(
                    "error", {"code": "generation_failed", "message": "Chat generation failed."}
                )
            return
        if isinstance(item, ChatDelta):
            reply.add(item)
            yield _sse_event(
                item.kind if item.kind == "thinking" else "answer", {"text": item.text}
            )


async def _stop_tasks(watcher: asyncio.Task[None], producer: asyncio.Task[None]) -> None:
    watcher.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await watcher
    if not producer.done():
        with contextlib.suppress(asyncio.CancelledError, TimeoutError):
            await asyncio.wait_for(producer, timeout=2.0)


def _thinking_cap_for(
    modes: Mapping[str, ModeConfig] | None,
    mode_name: str,
) -> int:
    if modes is not None and mode_name in modes:
        return modes[mode_name].final_max_thinking_tokens
    return DEFAULT_CHAT_THINKING_TOKENS


def register_chat_routes(
    app: FastAPI,
    *,
    store: SessionStore,
    get_llm: Callable[[], LLM | None],
    is_ready: Callable[[], bool],
    get_live_session_id: Callable[[], str | None],
    modes: Mapping[str, ModeConfig] | None = None,
    coordinator: ChatCoordinator | None = None,
    keepalive_interval_s: float = CHAT_KEEPALIVE_INTERVAL_S,
    token_budget: int = CHAT_CONTEXT_TOKEN_BUDGET,
    get_ready_reason: Callable[[], str | None] = lambda: None,
    on_activity: Callable[[], None] | None = None,
) -> ChatCoordinator:
    coord = coordinator or ChatCoordinator()
    app.state.chat_coordinator = coord

    @app.get("/api/sessions/{session_id}/chat")
    async def get_chat(session_id: str) -> Response:
        if (err := _validate_id(session_id)) is not None:
            return err
        try:
            messages = await asyncio.to_thread(get_chat_thread, store, session_id)
        except SessionNotFoundError:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        return JSONResponse(messages)

    @app.delete("/api/sessions/{session_id}/chat")
    async def delete_chat(session_id: str) -> Response:
        if (err := _validate_id(session_id)) is not None:
            return err
        try:
            await asyncio.to_thread(clear_chat_thread, store, session_id)
        except SessionNotFoundError:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        return Response(status_code=204)

    @app.post("/api/sessions/{session_id}/chat")
    async def post_chat(session_id: str, request: Request) -> Response:
        if (err := _validate_id(session_id)) is not None:
            return err
        parsed = _parse_chat_body(await request.body())
        if isinstance(parsed, JSONResponse):
            return parsed
        user_message, thinking_enabled = parsed
        llm = get_llm()
        if not is_ready() or llm is None:
            return JSONResponse(not_ready_payload(get_ready_reason()), status_code=503)
        if get_live_session_id() is not None:
            return _error(409, "live_session", "Chat is unavailable while a voice session is live.")
        session = await asyncio.to_thread(store.get_session, session_id)
        if session is None:
            return _error(404, "not_found", "Session not found.")
        cancel_event = asyncio.Event()
        if not coord.try_acquire(cancel_event):
            return _error(409, "chat_busy", "Another chat generation is already running.")
        if on_activity is not None:
            on_activity()
        try:
            thread = await asyncio.to_thread(get_chat_thread, store, session_id)
            prompt_result = build_chat_prompt(
                session, thread, user_message, token_budget=token_budget
            )
            max_thinking_tokens = _thinking_cap_for(modes, str(session.get("mode", "")))
        except BaseException:
            coord.release(cancel_event)
            raise
        reply = _ChatReply(user_message)

        async def save(*, truncated: bool) -> None:
            messages = reply.messages(truncated=truncated)
            await asyncio.to_thread(append_chat_messages, store, session_id, messages)

        async def event_stream() -> AsyncIterator[str]:
            producer, queue = _start_producer(
                lambda: llm.chat_stream(
                    prompt_result.messages,
                    thinking=thinking_enabled,
                    max_thinking_tokens=max_thinking_tokens,
                    max_tokens=DEFAULT_CHAT_ANSWER_TOKENS,
                    cancel_event=cancel_event,
                )
            )
            watcher = asyncio.create_task(_watch_disconnect(request, cancel_event))
            try:
                async for event in _relay(queue, reply, cancel_event, keepalive_interval_s):
                    yield event
                if reply.completed:
                    await save(truncated=False)
                    yield _sse_event(
                        "done",
                        {
                            "message_id": reply.message_id,
                            "thinking_ms": reply.thinking_ms,
                            "answer_tokens": len(reply.answer_parts),
                            "truncated": False,
                            "truncated_context": prompt_result.truncated_context,
                        },
                    )
            finally:
                cancel_event.set()
                with anyio.CancelScope(shield=True):
                    await _stop_tasks(watcher, producer)
                    if not reply.completed and not reply.errored and reply.has_content:
                        with contextlib.suppress(SessionNotFoundError, OSError):
                            await save(truncated=True)
                coord.release(cancel_event)
                if on_activity is not None:
                    on_activity()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return coord

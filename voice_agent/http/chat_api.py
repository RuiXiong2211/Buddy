import asyncio
import contextlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable, Mapping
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


def _parse_chat_body(raw_body: bytes) -> tuple[tuple[str, bool] | None, JSONResponse | None]:
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, JSONResponse(
            {"code": "invalid_request", "message": "Request body must be valid JSON."},
            status_code=422,
        )
    if not isinstance(payload, dict):
        return None, JSONResponse(
            {"code": "invalid_request", "message": "Request body must be a JSON object."},
            status_code=422,
        )
    message = payload.get("message")
    if not isinstance(message, str):
        return None, JSONResponse(
            {"code": "invalid_request", "message": "message must be a string."},
            status_code=422,
        )
    stripped = message.strip()
    if not stripped or len(stripped) > CHAT_MAX_MESSAGE_CHARS:
        return None, JSONResponse(
            {
                "code": "invalid_request",
                "message": f"message must be between 1 and {CHAT_MAX_MESSAGE_CHARS} characters.",
            },
            status_code=422,
        )
    thinking = payload.get("thinking", True)
    if not isinstance(thinking, bool):
        return None, JSONResponse(
            {"code": "invalid_request", "message": "thinking must be a boolean."},
            status_code=422,
        )
    return (stripped, thinking), None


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
        raw_body = await request.body()
        parsed, parse_err = _parse_chat_body(raw_body)
        if parse_err is not None or parsed is None:
            return parse_err or JSONResponse(
                {"code": "invalid_request", "message": "Invalid chat request."},
                status_code=422,
            )
        user_message, thinking_enabled = parsed
        llm = get_llm()
        if not is_ready() or llm is None:
            return JSONResponse(not_ready_payload(get_ready_reason()), status_code=503)
        if get_live_session_id() is not None:
            return JSONResponse(
                {
                    "code": "live_session",
                    "message": "Chat is unavailable while a voice session is live.",
                },
                status_code=409,
            )
        session = await asyncio.to_thread(store.get_session, session_id)
        if session is None:
            return JSONResponse(
                {"code": "not_found", "message": "Session not found."},
                status_code=404,
            )
        cancel_event = asyncio.Event()
        if not coord.try_acquire(cancel_event):
            return JSONResponse(
                {
                    "code": "chat_busy",
                    "message": "Another chat generation is already running.",
                },
                status_code=409,
            )
        if on_activity is not None:
            on_activity()
        try:
            thread = await asyncio.to_thread(get_chat_thread, store, session_id)
            prompt_result = build_chat_prompt(
                session,
                thread,
                user_message,
                token_budget=token_budget,
            )
            max_thinking_tokens = _thinking_cap_for(modes, str(session.get("mode", "")))
        except BaseException:
            coord.release(cancel_event)
            raise

        async def event_stream() -> AsyncIterator[str]:
            queue: asyncio.Queue[ChatDelta | BaseException | object] = asyncio.Queue()
            thinking_parts: list[str] = []
            answer_parts: list[str] = []
            thinking_start_s: float | None = None
            thinking_ms: int | None = None
            answer_tokens = 0
            completed = False
            errored = False
            assistant_id = uuid.uuid4().hex

            async def produce() -> None:
                try:
                    async for delta in llm.chat_stream(
                        prompt_result.messages,
                        thinking=thinking_enabled,
                        max_thinking_tokens=max_thinking_tokens,
                        max_tokens=DEFAULT_CHAT_ANSWER_TOKENS,
                        cancel_event=cancel_event,
                    ):
                        await queue.put(delta)
                except BaseException as exc:
                    await queue.put(exc)
                finally:
                    await queue.put(_DONE_SENTINEL)

            async def watch_disconnect() -> None:
                while not cancel_event.is_set():
                    try:
                        if await request.is_disconnected():
                            cancel_event.set()
                            return
                    except Exception:
                        return
                    await asyncio.sleep(0.05)

            producer = asyncio.create_task(produce())
            watcher = asyncio.create_task(watch_disconnect())
            try:
                while True:
                    try:
                        item = await asyncio.wait_for(queue.get(), timeout=keepalive_interval_s)
                    except TimeoutError:
                        if cancel_event.is_set():
                            break
                        yield ": keepalive\n\n"
                        continue
                    if item is _DONE_SENTINEL:
                        if not cancel_event.is_set() and not errored:
                            completed = True
                        break
                    if isinstance(item, BaseException):
                        errored = True
                        if not cancel_event.is_set():
                            logger.exception("chat generation failed: %s", item)
                            yield _sse_event(
                                "error",
                                {"code": "generation_failed", "message": "Chat generation failed."},
                            )
                        break
                    if not isinstance(item, ChatDelta):
                        continue
                    if item.kind == "thinking":
                        if thinking_start_s is None:
                            thinking_start_s = time.monotonic()
                        thinking_parts.append(item.text)
                        yield _sse_event("thinking", {"text": item.text})
                        continue
                    if thinking_start_s is not None and thinking_ms is None:
                        thinking_ms = max(0, int((time.monotonic() - thinking_start_s) * 1000))
                    answer_parts.append(item.text)
                    answer_tokens += 1
                    yield _sse_event("answer", {"text": item.text})

                if thinking_start_s is not None and thinking_ms is None:
                    thinking_ms = max(0, int((time.monotonic() - thinking_start_s) * 1000))

                if completed and not errored:
                    user_msg = make_chat_message(role="user", content=user_message)
                    assistant_msg = make_chat_message(
                        role="assistant",
                        content="".join(answer_parts),
                        thinking="".join(thinking_parts) if thinking_parts else None,
                        thinking_ms=thinking_ms,
                        truncated=False,
                        message_id=assistant_id,
                    )
                    await asyncio.to_thread(
                        append_chat_messages, store, session_id, [user_msg, assistant_msg]
                    )
                    yield _sse_event(
                        "done",
                        {
                            "message_id": assistant_id,
                            "thinking_ms": thinking_ms,
                            "answer_tokens": answer_tokens,
                            "truncated": False,
                            "truncated_context": prompt_result.truncated_context,
                        },
                    )
            finally:
                cancel_event.set()
                with anyio.CancelScope(shield=True):
                    watcher.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await watcher
                    if not producer.done():
                        with contextlib.suppress(asyncio.CancelledError, TimeoutError):
                            await asyncio.wait_for(producer, timeout=2.0)
                    if not completed and not errored and (thinking_parts or answer_parts):
                        if thinking_start_s is not None and thinking_ms is None:
                            thinking_ms = max(0, int((time.monotonic() - thinking_start_s) * 1000))
                        user_msg = make_chat_message(role="user", content=user_message)
                        assistant_msg = make_chat_message(
                            role="assistant",
                            content="".join(answer_parts),
                            thinking="".join(thinking_parts) if thinking_parts else None,
                            thinking_ms=thinking_ms,
                            truncated=True,
                            message_id=assistant_id,
                        )
                        with contextlib.suppress(SessionNotFoundError, OSError):
                            await asyncio.to_thread(
                                append_chat_messages, store, session_id, [user_msg, assistant_msg]
                            )
                coord.release(cancel_event)
                if on_activity is not None:
                    on_activity()

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    return coord

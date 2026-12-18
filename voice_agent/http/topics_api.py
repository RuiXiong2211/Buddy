import asyncio
import json
import logging
import random
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse, Response

from voice_agent.http.chat_api import ChatCoordinator
from voice_agent.http.models_api import not_ready_payload
from voice_agent.models.protocols import LLM
from voice_agent.storage.sessions import VALID_MODES, SessionStore
from voice_agent.topics import (
    GENERATION_FAILED_MESSAGE,
    VALID_PRESETS,
    TopicGenerationError,
    find_used_topic_match,
    generate_topic_with_llm,
    list_used_topics,
    suggest_curated_topics,
)

logger = logging.getLogger(__name__)

MAX_SUGGESTIONS_COUNT = 20
MAX_TOPIC_INPUT_CHARS = 300
MAX_THEME_INPUT_CHARS = 120


def _invalid(message: str) -> JSONResponse:
    return JSONResponse(
        {"code": "invalid_request", "message": message},
        status_code=422,
    )


def _parse_json_object(raw_body: bytes) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, _invalid("Request body must be valid JSON.")
    if not isinstance(payload, dict):
        return None, _invalid("Request body must be a JSON object.")
    return payload, None


def _parse_mode_and_preset(
    mode: Any,
    preset: Any,
) -> tuple[tuple[str, str | None] | None, JSONResponse | None]:
    if not isinstance(mode, str) or mode not in VALID_MODES:
        return None, _invalid("mode must be 'system_design' or 'toastmasters'.")
    if preset is not None:
        if not isinstance(preset, str) or preset not in VALID_PRESETS:
            return None, _invalid("preset must be 'tm_standard' or 'tm_topics'.")
    return (mode, preset), None


def _optional_text(
    payload: dict[str, Any],
    key: str,
    max_chars: int,
) -> tuple[str | None, JSONResponse | None]:
    value = payload.get(key)
    if value is None:
        return None, None
    if not isinstance(value, str):
        return None, _invalid(f"{key} must be a string.")
    stripped = value.strip()
    if len(stripped) > max_chars:
        return None, _invalid(f"{key} must be at most {max_chars} characters.")
    return stripped or None, None


def register_topics_routes(
    app: FastAPI,
    *,
    store: SessionStore,
    get_llm: Callable[[], LLM | None],
    is_ready: Callable[[], bool],
    get_live_session_id: Callable[[], str | None],
    coordinator: ChatCoordinator | None = None,
    rng_factory: Callable[[], random.Random] | None = None,
    get_ready_reason: Callable[[], str | None] = lambda: None,
    on_activity: Callable[[], None] | None = None,
) -> None:
    @app.get("/api/topics/suggestions")
    async def get_topic_suggestions(
        mode: str = Query(...),
        preset: str | None = Query(default=None),
        count: int = Query(default=6),
    ) -> Response:
        if mode not in VALID_MODES:
            return JSONResponse({"detail": "invalid mode"}, status_code=400)
        if preset is not None and preset not in VALID_PRESETS:
            return JSONResponse({"detail": "invalid preset"}, status_code=400)
        if count < 1 or count > MAX_SUGGESTIONS_COUNT:
            return JSONResponse(
                {"detail": f"count must be between 1 and {MAX_SUGGESTIONS_COUNT}"},
                status_code=400,
            )
        used = await asyncio.to_thread(list_used_topics, store, mode)
        rng = rng_factory() if rng_factory is not None else None
        topics = suggest_curated_topics(
            mode,
            preset=preset,
            used_topics=used,
            count=count,
            rng=rng,
        )
        return JSONResponse({"topics": topics})

    @app.post("/api/topics/check")
    async def post_topic_check(request: Request) -> Response:
        payload, err = _parse_json_object(await request.body())
        if err is not None or payload is None:
            return err or _invalid("Invalid request.")
        parsed_mode, mode_err = _parse_mode_and_preset(payload.get("mode"), payload.get("preset"))
        if mode_err is not None or parsed_mode is None:
            return mode_err or _invalid("Invalid mode.")
        mode, _preset = parsed_mode
        raw_topic = payload.get("topic")
        if not isinstance(raw_topic, str):
            return _invalid("topic must be a string.")
        cleaned = raw_topic.strip()
        if len(cleaned) > MAX_TOPIC_INPUT_CHARS:
            return _invalid(f"topic must be at most {MAX_TOPIC_INPUT_CHARS} characters.")
        if not cleaned:
            return JSONResponse({"ok": True})
        match = await asyncio.to_thread(find_used_topic_match, store, mode, cleaned)
        if match is None:
            return JSONResponse({"ok": True})
        return JSONResponse(
            {
                "ok": False,
                "session_id": match["session_id"],
                "matched_title": match["matched_title"],
                "started_at": match["started_at"],
            }
        )

    @app.post("/api/topics/generate")
    async def post_topic_generate(request: Request) -> Response:
        payload, err = _parse_json_object(await request.body())
        if err is not None or payload is None:
            return err or _invalid("Invalid request.")
        parsed_mode, mode_err = _parse_mode_and_preset(payload.get("mode"), payload.get("preset"))
        if mode_err is not None or parsed_mode is None:
            return mode_err or _invalid("Invalid mode.")
        mode, preset = parsed_mode
        theme, theme_err = _optional_text(payload, "theme", MAX_THEME_INPUT_CHARS)
        if theme_err is not None:
            return theme_err
        suggestion, suggestion_err = _optional_text(payload, "suggestion", MAX_TOPIC_INPUT_CHARS)
        if suggestion_err is not None:
            return suggestion_err

        llm = get_llm()
        if not is_ready() or llm is None:
            return JSONResponse(not_ready_payload(get_ready_reason()), status_code=503)
        if get_live_session_id() is not None:
            return JSONResponse(
                {
                    "code": "live_session",
                    "message": "Topic generation is unavailable while a voice session is live.",
                },
                status_code=409,
            )
        cancel_event = asyncio.Event()
        if coordinator is not None and not coordinator.try_acquire(cancel_event):
            return JSONResponse(
                {
                    "code": "chat_busy",
                    "message": "Another model request is already running.",
                },
                status_code=409,
            )
        if on_activity is not None:
            on_activity()
        try:
            used = await asyncio.to_thread(list_used_topics, store, mode)
            rng = rng_factory() if rng_factory is not None else None
            topic = await generate_topic_with_llm(
                llm,
                mode=mode,
                preset=preset,
                theme=theme,
                suggestion=suggestion,
                used_topics=used,
                cancel_event=cancel_event,
                rng=rng,
            )
            return JSONResponse({"topic": topic, "source": "model"})
        except TopicGenerationError as exc:
            msg = str(exc) or GENERATION_FAILED_MESSAGE
            return JSONResponse(
                {"code": "generation_exhausted", "error": msg, "message": msg},
                status_code=422,
            )
        except Exception as exc:
            logger.exception("topic generation failed: %s", exc)
            return JSONResponse(
                {
                    "code": "generation_failed",
                    "error": GENERATION_FAILED_MESSAGE,
                    "message": GENERATION_FAILED_MESSAGE,
                },
                status_code=500,
            )
        finally:
            cancel_event.set()
            if coordinator is not None:
                coordinator.release(cancel_event)
            if on_activity is not None:
                on_activity()

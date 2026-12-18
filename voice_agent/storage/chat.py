import contextlib
import json
import logging
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from voice_agent.storage.sessions import (
    SessionNotFoundError,
    SessionStore,
    atomic_write_json,
    utc_iso,
)

logger = logging.getLogger(__name__)

CHAT_FILENAME = "chat.json"


def make_chat_message(
    *,
    role: str,
    content: str,
    thinking: str | None = None,
    thinking_ms: int | None = None,
    truncated: bool = False,
    message_id: str | None = None,
    created_at: str | None = None,
) -> dict[str, Any]:
    return {
        "id": message_id or uuid.uuid4().hex,
        "role": role,
        "content": content,
        "thinking": thinking,
        "thinking_ms": thinking_ms,
        "created_at": created_at or utc_iso(),
        "truncated": bool(truncated),
    }


def _normalize_message(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    msg_id = raw.get("id")
    role = raw.get("role")
    content = raw.get("content")
    created_at = raw.get("created_at")
    if (
        not isinstance(msg_id, str)
        or role not in ("user", "assistant")
        or not isinstance(content, str)
        or not isinstance(created_at, str)
    ):
        return None
    raw_thinking = raw.get("thinking")
    thinking = raw_thinking if isinstance(raw_thinking, str) else None
    raw_ms = raw.get("thinking_ms")
    thinking_ms = (
        raw_ms if isinstance(raw_ms, int) and not isinstance(raw_ms, bool) and raw_ms >= 0 else None
    )
    truncated = bool(raw.get("truncated", False))
    return {
        "id": msg_id,
        "role": role,
        "content": content,
        "thinking": thinking,
        "thinking_ms": thinking_ms,
        "created_at": created_at,
        "truncated": truncated,
    }


def _chat_path(store: SessionStore, session_id: str) -> Path:
    if not store.session_exists(session_id):
        raise SessionNotFoundError(session_id)
    return store.sessions_dir / session_id / CHAT_FILENAME


def get_chat_thread(store: SessionStore, session_id: str) -> list[dict[str, Any]]:
    path = _chat_path(store, session_id)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        logger.warning("ignoring corrupt chat file %s: %s", path, exc)
        return []
    raw_messages = raw.get("messages") if isinstance(raw, dict) else raw
    if not isinstance(raw_messages, list):
        return []
    result: list[dict[str, Any]] = []
    for item in raw_messages:
        normalized = _normalize_message(item)
        if normalized is not None:
            result.append(normalized)
    return result


def save_chat_thread(
    store: SessionStore,
    session_id: str,
    messages: Sequence[Mapping[str, Any]],
) -> None:
    path = _chat_path(store, session_id)
    payload = {"schema_version": 1, "messages": [dict(m) for m in messages]}
    atomic_write_json(path, payload, indent=2)


def append_chat_messages(
    store: SessionStore,
    session_id: str,
    new_messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    existing = get_chat_thread(store, session_id)
    combined = [*existing, *(dict(m) for m in new_messages)]
    save_chat_thread(store, session_id, combined)
    return combined


def clear_chat_thread(store: SessionStore, session_id: str) -> None:
    path = _chat_path(store, session_id)
    with contextlib.suppress(FileNotFoundError):
        path.unlink()

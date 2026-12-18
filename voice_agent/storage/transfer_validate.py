import base64
import binascii
import hashlib
import json
from collections.abc import Mapping
from typing import Any

from voice_agent.storage.record import VALID_MODES, default_status_block
from voice_agent.storage.sessions import (
    MAX_DIAGRAM_PNG_BYTES,
    PNG_SIGNATURE,
    generate_session_id,
    is_valid_session_id,
)

EXPORT_SCHEMA_VERSION = 1
_ACTIVE_JOB_STATUSES = frozenset(("pending", "running"))
_VALID_JOB_STATUSES = frozenset(("none", "pending", "running", "done", "failed", "skipped"))


class ImportValidationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


class ImportConflictError(Exception):
    def __init__(self, session_id: str) -> None:
        super().__init__(f"Session {session_id} already exists with different content.")
        self.session_id = session_id


def sanitize_job_block(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return default_status_block()
    status = raw.get("status")
    if not isinstance(status, str) or status not in _VALID_JOB_STATUSES:
        return default_status_block()
    if status in _ACTIVE_JOB_STATUSES:
        return {"status": "failed", "error": "interrupted"}
    return dict(raw)


def normalize_transcript_entry(raw: Any, index: int) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ImportValidationError("invalid_transcript", f"transcript[{index}] must be an object")
    speaker = raw.get("speaker")
    text = raw.get("text")
    if speaker not in ("user", "agent") or not isinstance(text, str):
        raise ImportValidationError(
            "invalid_transcript", f"transcript[{index}] must have valid speaker and text"
        )
    status = raw.get("status", "final")
    if status not in ("final", "interrupted"):
        status = "final"
    turn_id = raw.get("turn_id", index)
    if not isinstance(turn_id, int) or isinstance(turn_id, bool) or turn_id < 0:
        turn_id = index
    at_ms = raw.get("at_ms", 0)
    if not isinstance(at_ms, int) or isinstance(at_ms, bool) or at_ms < 0:
        at_ms = 0
    played_ms = raw.get("played_ms")
    if not isinstance(played_ms, int) or isinstance(played_ms, bool) or played_ms < 0:
        played_ms = None
    entry: dict[str, Any] = {
        "speaker": speaker,
        "text": text,
        "status": status,
        "turn_id": turn_id,
        "played_ms": played_ms,
        "at_ms": at_ms,
    }
    for key in ("audio_start_ms", "audio_end_ms"):
        val = raw.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            entry[key] = val
    return entry


def normalize_chat_entries(raw_chat: Any) -> list[dict[str, Any]]:
    if raw_chat is None:
        return []
    if not isinstance(raw_chat, list):
        raise ImportValidationError("invalid_chat", "chat must be a list")
    result: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_chat):
        if not isinstance(item, Mapping):
            raise ImportValidationError("invalid_chat", f"chat[{idx}] must be an object")
        msg_id = item.get("id")
        role = item.get("role")
        content = item.get("content")
        created_at = item.get("created_at")
        if (
            not isinstance(msg_id, str)
            or role not in ("user", "assistant")
            or not isinstance(content, str)
            or not isinstance(created_at, str)
        ):
            raise ImportValidationError("invalid_chat", f"chat[{idx}] has invalid fields")
        thinking = item.get("thinking")
        thinking_ms = item.get("thinking_ms")
        result.append(
            {
                "id": msg_id,
                "role": role,
                "content": content,
                "thinking": thinking if isinstance(thinking, str) else None,
                "thinking_ms": (
                    thinking_ms
                    if isinstance(thinking_ms, int)
                    and not isinstance(thinking_ms, bool)
                    and thinking_ms >= 0
                    else None
                ),
                "created_at": created_at,
                "truncated": bool(item.get("truncated", False)),
            }
        )
    return result


def decode_optional_png(raw: Any) -> bytes | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not raw or raw.startswith("data:") or "," in raw:
        raise ImportValidationError("invalid_diagram_png", "diagram_png_base64 must be raw base64")
    try:
        decoded = base64.b64decode(raw, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ImportValidationError(
            "invalid_diagram_png", "diagram_png_base64 is not valid base64"
        ) from exc
    if len(decoded) > MAX_DIAGRAM_PNG_BYTES:
        raise ImportValidationError("invalid_diagram_png", "diagram_png_base64 exceeds 6 MB limit")
    if not decoded.startswith(PNG_SIGNATURE):
        raise ImportValidationError("invalid_diagram_png", "diagram_png_base64 is not a valid PNG")
    return decoded


def compute_content_hash(canonical: Mapping[str, Any]) -> str:
    blob = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(blob).hexdigest()


def parse_import_bundle(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        raise ImportValidationError("invalid_payload", "Export file must be a JSON object.")
    version = raw.get("schema_version")
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        raise ImportValidationError("invalid_schema_version", "Missing or invalid schema_version.")
    if version > EXPORT_SCHEMA_VERSION:
        raise ImportValidationError(
            "unsupported_schema_version",
            f"Unsupported schema_version {version}; max supported is {EXPORT_SCHEMA_VERSION}.",
        )
    sess = raw.get("session")
    if not isinstance(sess, Mapping):
        raise ImportValidationError("invalid_session", "Missing session object.")
    mode = sess.get("mode")
    if not isinstance(mode, str) or mode not in VALID_MODES:
        raise ImportValidationError(
            "invalid_mode", "Session mode must be system_design or toastmasters."
        )
    started_at = sess.get("started_at")
    title = sess.get("title")
    if not isinstance(started_at, str) or not started_at.strip():
        raise ImportValidationError("invalid_started_at", "Session started_at must be a string.")
    if not isinstance(title, str) or not title.strip():
        raise ImportValidationError("invalid_title", "Session title must be a non-empty string.")
    raw_id = sess.get("id")
    if raw_id is None or raw_id == "":
        session_id = generate_session_id()
    elif isinstance(raw_id, str) and is_valid_session_id(raw_id):
        session_id = raw_id
    else:
        raise ImportValidationError("invalid_session_id", f"Invalid session id: {raw_id!r}")
    topic = sess.get("topic", "")
    if not isinstance(topic, str):
        raise ImportValidationError("invalid_topic", "Session topic must be a string.")
    ended_at = sess.get("ended_at")
    if ended_at is not None and not isinstance(ended_at, str):
        raise ImportValidationError(
            "invalid_ended_at", "Session ended_at must be a string or null."
        )
    raw_dur = sess.get("active_duration_ms", 0)
    if not isinstance(raw_dur, int) or isinstance(raw_dur, bool) or raw_dur < 0:
        raise ImportValidationError(
            "invalid_duration", "Session active_duration_ms must be a non-negative integer."
        )
    raw_persona = sess.get("persona")
    persona = raw_persona.strip() if isinstance(raw_persona, str) and raw_persona.strip() else None
    raw_transcript = raw.get("transcript")
    if not isinstance(raw_transcript, list):
        raise ImportValidationError("invalid_transcript", "transcript must be a list.")
    transcript = [
        normalize_transcript_entry(entry, idx) for idx, entry in enumerate(raw_transcript)
    ]
    notes = raw.get("notes", "")
    if not isinstance(notes, str):
        raise ImportValidationError("invalid_notes", "notes must be a string.")
    diagram = raw.get("diagram")
    if diagram is not None and not isinstance(diagram, dict):
        raise ImportValidationError("invalid_diagram", "diagram must be an object or null.")
    diagram_png = decode_optional_png(raw.get("diagram_png_base64"))
    raw_metrics = raw.get("metrics")
    if raw_metrics is not None and not isinstance(raw_metrics, dict):
        raise ImportValidationError("invalid_metrics", "metrics must be an object or null.")
    raw_mode_cfg = sess.get("mode_config")
    raw_delivered = sess.get("speech_eval_delivered")
    return {
        "canonical": {
            "id": session_id,
            "mode": mode,
            "title": title.strip(),
            "topic": topic,
            "persona": persona,
            "started_at": started_at,
            "ended_at": ended_at,
            "active_duration_ms": raw_dur,
            "transcript": transcript,
            "notes": notes,
            "diagram": diagram,
            "diagram_analysis": sanitize_job_block(raw.get("diagram_analysis")),
            "scorecard": sanitize_job_block(raw.get("scorecard")),
            "metrics": dict(raw_metrics) if isinstance(raw_metrics, dict) else None,
            "written_evaluation": sanitize_job_block(raw.get("written_evaluation")),
            "chat": normalize_chat_entries(raw.get("chat")),
            "mode_config": dict(raw_mode_cfg) if isinstance(raw_mode_cfg, dict) else None,
            "speech_eval_delivered": raw_delivered if isinstance(raw_delivered, bool) else None,
        },
        "diagram_png": diagram_png,
    }

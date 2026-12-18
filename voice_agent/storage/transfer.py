import base64
import json
from collections.abc import Iterator, Mapping
from typing import Any

from voice_agent.storage.chat import get_chat_thread, save_chat_thread
from voice_agent.storage.record import SCHEMA_VERSION, default_audio_block, default_status_block
from voice_agent.storage.sessions import SessionStore, generate_session_id, utc_iso
from voice_agent.storage.transfer_validate import (
    EXPORT_SCHEMA_VERSION,
    ImportConflictError,
    ImportValidationError,
    compute_content_hash,
    normalize_transcript_entry,
    parse_import_bundle,
    sanitize_job_block,
)

APP_VERSION = "0.1.0"
MAX_EXPORT_DIAGRAM_PNG_BYTES = 2 * 1024 * 1024
MAX_IMPORT_BODY_BYTES = 20 * 1024 * 1024
_STREAM_CHUNK_CHARS = 64 * 1024

__all__ = [
    "APP_VERSION",
    "EXPORT_SCHEMA_VERSION",
    "MAX_EXPORT_DIAGRAM_PNG_BYTES",
    "MAX_IMPORT_BODY_BYTES",
    "ImportConflictError",
    "ImportValidationError",
    "build_export_payload",
    "import_session_payload",
    "iter_export_json",
]


def build_export_payload(store: SessionStore, session_id: str) -> dict[str, Any] | None:
    record = store.get_session(session_id)
    if record is None:
        return None
    chat = get_chat_thread(store, session_id)
    png_bytes = store.get_diagram_png(session_id)
    diagram_png_b64: str | None = None
    if png_bytes is not None and len(png_bytes) < MAX_EXPORT_DIAGRAM_PNG_BYTES:
        diagram_png_b64 = base64.b64encode(png_bytes).decode("ascii")
    session_meta: dict[str, Any] = {
        "id": record["id"],
        "title": record["title"],
        "mode": record["mode"],
        "persona": record.get("persona"),
        "topic": record.get("topic", ""),
        "started_at": record["started_at"],
        "ended_at": record["ended_at"],
        "active_duration_ms": record["active_duration_ms"],
        "status": record["status"],
    }
    if isinstance(record.get("mode_config"), dict):
        session_meta["mode_config"] = record["mode_config"]
    if isinstance(record.get("speech_eval_delivered"), bool):
        session_meta["speech_eval_delivered"] = record["speech_eval_delivered"]
    raw_audio = record.get("audio")
    audio: dict[str, Any] = raw_audio if isinstance(raw_audio, dict) else default_audio_block()
    payload: dict[str, Any] = {
        "schema_version": EXPORT_SCHEMA_VERSION,
        "exported_at": utc_iso(),
        "app_version": APP_VERSION,
        "session": session_meta,
        "transcript": record.get("transcript", []),
        "notes": record.get("notes", ""),
        "diagram": record.get("diagram"),
        "diagram_analysis": record.get("diagram_analysis", default_status_block()),
        "scorecard": record.get("scorecard", default_status_block()),
        "metrics": record.get("metrics"),
        "written_evaluation": record.get("written_evaluation", default_status_block()),
        "chat": chat,
        "audio": {
            "recorded": bool(audio.get("recorded", False)),
            "duration_ms": int(audio.get("duration_ms", 0)),
        },
    }
    if diagram_png_b64 is not None:
        payload["diagram_png_base64"] = diagram_png_b64
    return payload


def iter_export_json(payload: Mapping[str, Any]) -> Iterator[bytes]:
    encoder = json.JSONEncoder(ensure_ascii=False, indent=2)
    buf: list[str] = []
    size = 0
    for chunk in encoder.iterencode(payload):
        buf.append(chunk)
        size += len(chunk)
        if size >= _STREAM_CHUNK_CHARS:
            yield "".join(buf).encode("utf-8")
            buf.clear()
            size = 0
    if buf:
        yield "".join(buf).encode("utf-8")


def _existing_session_hash(store: SessionStore, session_id: str) -> str | None:
    record = store.get_session(session_id)
    if record is None:
        return None
    chat = get_chat_thread(store, session_id)
    transcript = [
        normalize_transcript_entry(entry, idx)
        for idx, entry in enumerate(record.get("transcript", []))
    ]
    return compute_content_hash(
        {
            "id": session_id,
            "mode": str(record["mode"]),
            "title": str(record["title"]),
            "topic": str(record.get("topic", "")),
            "persona": record.get("persona") if isinstance(record.get("persona"), str) else None,
            "started_at": str(record["started_at"]),
            "ended_at": record.get("ended_at") if isinstance(record.get("ended_at"), str) else None,
            "active_duration_ms": int(record.get("active_duration_ms", 0)),
            "transcript": transcript,
            "notes": str(record.get("notes", "")),
            "diagram": record.get("diagram") if isinstance(record.get("diagram"), dict) else None,
            "diagram_analysis": sanitize_job_block(record.get("diagram_analysis")),
            "scorecard": sanitize_job_block(record.get("scorecard")),
            "metrics": (
                dict(record["metrics"]) if isinstance(record.get("metrics"), Mapping) else None
            ),
            "written_evaluation": sanitize_job_block(record.get("written_evaluation")),
            "chat": chat,
            "mode_config": (
                dict(record["mode_config"])
                if isinstance(record.get("mode_config"), Mapping)
                else None
            ),
            "speech_eval_delivered": (
                record.get("speech_eval_delivered")
                if isinstance(record.get("speech_eval_delivered"), bool)
                else None
            ),
        }
    )


def _rewrite_session_id_refs(value: Any, old_id: str, new_id: str) -> Any:
    if not old_id or old_id == new_id:
        return value
    if isinstance(value, str):
        return value.replace(f"/api/sessions/{old_id}/", f"/api/sessions/{new_id}/").replace(
            f"{old_id}:", f"{new_id}:"
        )
    if isinstance(value, list):
        return [_rewrite_session_id_refs(item, old_id, new_id) for item in value]
    if isinstance(value, dict):
        return {k: _rewrite_session_id_refs(v, old_id, new_id) for k, v in value.items()}
    return value


def _allocate_copy_id(store: SessionStore, orig_id: str) -> str:
    candidate = generate_session_id()
    while candidate == orig_id or store.session_exists(candidate):
        candidate = generate_session_id()
    return candidate


def import_session_payload(
    store: SessionStore,
    raw: Any,
    *,
    as_copy: bool = False,
) -> dict[str, Any]:
    bundle = parse_import_bundle(raw)
    c = bundle["canonical"]
    orig_id = c["id"]
    if as_copy:
        session_id = _allocate_copy_id(store, orig_id)
        title = f"{c['title']} (copy)"
        transcript = _rewrite_session_id_refs(c["transcript"], orig_id, session_id)
        notes = _rewrite_session_id_refs(c["notes"], orig_id, session_id)
        diagram = _rewrite_session_id_refs(c["diagram"], orig_id, session_id)
        diagram_analysis = _rewrite_session_id_refs(c["diagram_analysis"], orig_id, session_id)
        scorecard = _rewrite_session_id_refs(c["scorecard"], orig_id, session_id)
        written_evaluation = _rewrite_session_id_refs(c["written_evaluation"], orig_id, session_id)
        chat = _rewrite_session_id_refs(c["chat"], orig_id, session_id)
    else:
        session_id = orig_id
        incoming_hash = compute_content_hash(c)
        if store.session_exists(session_id):
            if _existing_session_hash(store, session_id) == incoming_hash:
                return {"id": session_id, "created": False}
            raise ImportConflictError(session_id)
        title = c["title"]
        transcript = c["transcript"]
        notes = c["notes"]
        diagram = c["diagram"]
        diagram_analysis = c["diagram_analysis"]
        scorecard = c["scorecard"]
        written_evaluation = c["written_evaluation"]
        chat = c["chat"]

    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "id": session_id,
        "mode": c["mode"],
        "title": title,
        "topic": c["topic"],
        "started_at": c["started_at"],
        "ended_at": c["ended_at"] or utc_iso(),
        "active_duration_ms": c["active_duration_ms"],
        "status": "ended",
        "turns": len(transcript),
        "transcript": transcript,
        "diagram_analysis": diagram_analysis,
        "scorecard": scorecard,
        "written_evaluation": written_evaluation,
        "audio": default_audio_block(),
        "imported": True,
    }
    if c["persona"] is not None:
        record["persona"] = c["persona"]
    if c["metrics"] is not None:
        record["metrics"] = c["metrics"]
    if c["mode_config"] is not None:
        record["mode_config"] = c["mode_config"]
    if c["speech_eval_delivered"] is not None:
        record["speech_eval_delivered"] = c["speech_eval_delivered"]
    store.save_session(record)
    diagram_png = bundle["diagram_png"]
    if notes or diagram is not None or diagram_png is not None:
        store.save_workspace(session_id, notes=notes, diagram=diagram, diagram_png=diagram_png)
    if chat:
        save_chat_thread(store, session_id, chat)
    if as_copy:
        return {"id": session_id, "created": True, "copied_from": orig_id}
    return {"id": session_id, "created": True}

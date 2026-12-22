from collections.abc import Mapping
from typing import Any

SCHEMA_VERSION = 1
VALID_MODES = frozenset(("system_design", "toastmasters"))
VALID_STATUSES = frozenset(("in_progress", "paused", "ended", "abandoned"))
DEFAULT_TITLES: dict[str, str] = {
    "system_design": "System design interview",
    "toastmasters": "Toastmasters speech",
}


def has_content(record: Mapping[str, Any]) -> bool:
    transcript = record.get("transcript")
    if not isinstance(transcript, list):
        return False
    return any(isinstance(t, dict) and t.get("speaker") in ("user", "agent") for t in transcript)


def is_resumable(record: Mapping[str, Any]) -> bool:
    return record.get("status") == "paused" and has_content(record)


def default_title_for(mode: str, topic: str | None) -> str:
    cleaned = (topic or "").strip()
    if cleaned:
        return cleaned
    return DEFAULT_TITLES.get(mode, mode)


def default_diagram_analysis() -> dict[str, Any]:
    return {"status": "none"}


def default_status_block() -> dict[str, Any]:
    return {"status": "none"}


COMPRESSION_STATUSES = frozenset(("none", "pending", "running", "done", "failed"))


def default_audio_block() -> dict[str, Any]:
    return {"recorded": False, "duration_ms": 0, "compression": {"status": "none"}, "bytes": 0}


def _non_negative_int(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def _normalize_audio(raw: Any) -> dict[str, Any]:
    block = default_audio_block()
    if not isinstance(raw, dict):
        return block
    compression = raw.get("compression")
    if isinstance(compression, dict) and compression.get("status") in COMPRESSION_STATUSES:
        block["compression"] = dict(compression)
    block["recorded"] = raw.get("recorded") is True
    block["duration_ms"] = _non_negative_int(raw.get("duration_ms"))
    block["bytes"] = _non_negative_int(raw.get("bytes"))
    return block


def _normalize_status_block(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict) and isinstance(raw.get("status"), str):
        return dict(raw)
    return default_status_block()


def _normalize_context_summary(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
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
    return {
        "through_turn": through_turn,
        "text": text.strip(),
        "model": model,
        "updated_at": updated_at,
    }


def normalize_session_record(session_id: str, raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or raw.get("id") != session_id:
        return None
    mode = raw.get("mode")
    started_at = raw.get("started_at")
    status = raw.get("status")
    transcript = raw.get("transcript", [])
    if (
        not isinstance(mode, str)
        or not isinstance(started_at, str)
        or status not in VALID_STATUSES
        or not isinstance(transcript, list)
    ):
        return None
    topic = raw.get("topic") if isinstance(raw.get("topic"), str) else ""
    title = (
        raw.get("title") if isinstance(raw.get("title"), str) else default_title_for(mode, topic)
    )
    ended_at = raw.get("ended_at") if isinstance(raw.get("ended_at"), str) else None
    raw_dur = raw.get("active_duration_ms", 0)
    duration_ms = raw_dur if isinstance(raw_dur, int) and not isinstance(raw_dur, bool) else 0
    raw_turns = raw.get("turns")
    turns = (
        raw_turns
        if isinstance(raw_turns, int) and not isinstance(raw_turns, bool)
        else len(transcript)
    )
    raw_schema = raw.get("schema_version", SCHEMA_VERSION)
    schema_ver = (
        raw_schema
        if isinstance(raw_schema, int) and not isinstance(raw_schema, bool)
        else SCHEMA_VERSION
    )
    record: dict[str, Any] = {
        "schema_version": schema_ver,
        "id": session_id,
        "mode": mode,
        "title": title,
        "topic": topic,
        "started_at": started_at,
        "ended_at": ended_at,
        "active_duration_ms": max(0, duration_ms),
        "status": status,
        "turns": max(0, turns),
        "transcript": transcript,
        "diagram_analysis": _normalize_status_block(raw.get("diagram_analysis")),
        "scorecard": _normalize_status_block(raw.get("scorecard")),
        "written_evaluation": _normalize_status_block(raw.get("written_evaluation")),
        "audio": _normalize_audio(raw.get("audio")),
    }
    if isinstance(raw.get("audio_recording"), bool):
        record["audio_recording"] = raw["audio_recording"]
    raw_persona = raw.get("persona")
    if isinstance(raw_persona, str) and raw_persona.strip():
        record["persona"] = raw_persona.strip()
    raw_metrics = raw.get("metrics")
    if isinstance(raw_metrics, dict):
        record["metrics"] = dict(raw_metrics)
    raw_delivered = raw.get("speech_eval_delivered")
    if isinstance(raw_delivered, bool):
        record["speech_eval_delivered"] = raw_delivered
    raw_mode_cfg = raw.get("mode_config")
    if isinstance(raw_mode_cfg, dict):
        record["mode_config"] = dict(raw_mode_cfg)
    raw_summary = _normalize_context_summary(raw.get("context_summary"))
    if raw_summary is not None:
        record["context_summary"] = raw_summary
    if raw.get("imported") is True:
        record["imported"] = True
    return record


def _number(value: Any) -> float | None:
    return value if isinstance(value, int | float) and not isinstance(value, bool) else None


def _score_summary(scorecard: Any) -> dict[str, Any] | None:
    if not isinstance(scorecard, Mapping) or scorecard.get("status") != "done":
        return None
    axes = scorecard.get("axes")
    return {
        "overall": _number(scorecard.get("overall_score")),
        "axes": {
            axis["id"]: _number(axis.get("score")) if axis.get("covered") is True else None
            for axis in (axes if isinstance(axes, list) else [])
            if isinstance(axis, Mapping) and isinstance(axis.get("id"), str)
        },
    }


def summary_from_record(record: Mapping[str, Any]) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "id": record["id"],
        "mode": record["mode"],
        "title": record["title"],
        "started_at": record["started_at"],
        "ended_at": record["ended_at"],
        "active_duration_ms": record["active_duration_ms"],
        "status": record["status"],
        "turns": record["turns"],
        "resumable": is_resumable(record),
    }
    persona = record.get("persona")
    if isinstance(persona, str) and persona.strip():
        summary["persona"] = persona.strip()
    if record.get("imported") is True:
        summary["imported"] = True
    scores = _score_summary(record.get("scorecard"))
    if scores is not None:
        summary["scores"] = scores
    metrics = record.get("metrics")
    pace = _number(metrics.get("words_per_minute")) if isinstance(metrics, Mapping) else None
    if pace is not None:
        summary["words_per_minute"] = pace
    return summary

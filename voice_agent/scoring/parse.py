import json
import re
from collections.abc import Mapping, Sequence
from typing import Any, TypeGuard

SCORECARD_AXIS_IDS: tuple[str, ...] = (
    "requirements",
    "capacity",
    "api_data",
    "scaling",
    "tradeoffs",
    "communication",
)
_AXIS_ID_SET = frozenset(SCORECARD_AXIS_IDS)
VALID_OVERALL_BARS = frozenset(("below", "borderline", "meets", "exceeds"))
WRITTEN_EVAL_FIELDS: tuple[str, ...] = (
    "commend_1",
    "recommend",
    "commend_2",
    "summary",
    "focus_next",
)

_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_QUOTE_RE = re.compile(r'"([^"]{4,})"')


class ScoreValidationError(ValueError):
    def __init__(self, message: str, *, code: str = "invalid_json") -> None:
        super().__init__(message)
        self.code = code


def _is_strict_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _find_balanced_object(text: str) -> str | None:
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def extract_json_object(raw: str) -> dict[str, Any]:
    cleaned = raw.strip()
    if not cleaned:
        raise ScoreValidationError("empty model output", code="empty_response")
    candidates: list[str] = []
    for match in _FENCE_RE.finditer(cleaned):
        inner = match.group(1).strip()
        if inner:
            candidates.append(inner)
    candidates.append(cleaned)
    for candidate in candidates:
        snippet = _find_balanced_object(candidate)
        if snippet is None:
            continue
        try:
            parsed = json.loads(snippet)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    raise ScoreValidationError("no valid JSON object found", code="invalid_json")


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def _build_corpus(transcript: Sequence[Mapping[str, Any]], notes: str = "") -> str:
    parts: list[str] = []
    for entry in transcript:
        text = entry.get("text")
        if isinstance(text, str) and text.strip():
            parts.append(text)
    if notes.strip():
        parts.append(notes)
    return _normalize_text(" ".join(parts))


def _build_user_corpus(transcript: Sequence[Mapping[str, Any]]) -> str:
    parts = [
        str(entry.get("text", ""))
        for entry in transcript
        if entry.get("speaker") == "user" and isinstance(entry.get("text"), str)
    ]
    return _normalize_text(" ".join(parts))


def _resolve_evidence_turn(turn: int, norm_quote: str, turn_texts: Sequence[str]) -> int:
    if 1 <= turn <= len(turn_texts) and norm_quote in turn_texts[turn - 1]:
        return turn
    for idx, text in enumerate(turn_texts, start=1):
        if norm_quote in text:
            return idx
    return turn


def _validate_evidence(
    raw_evidence: Any, corpus: str, turn_texts: Sequence[str], axis_id: str
) -> tuple[list[dict[str, Any]], bool]:
    if not isinstance(raw_evidence, list):
        raise ScoreValidationError(f"axis {axis_id}: evidence must be a list")
    verified: list[dict[str, Any]] = []
    original_count = 0
    for item in raw_evidence:
        if not isinstance(item, dict):
            raise ScoreValidationError(f"axis {axis_id}: evidence item must be an object")
        turn = item.get("turn")
        quote = item.get("quote")
        if not _is_strict_int(turn) or turn < 1:
            raise ScoreValidationError(f"axis {axis_id}: evidence turn must be a positive int")
        if not isinstance(quote, str) or not quote.strip():
            raise ScoreValidationError(f"axis {axis_id}: evidence quote must be non-empty string")
        original_count += 1
        norm_quote = _normalize_text(quote)
        if norm_quote and norm_quote in corpus:
            resolved_turn = _resolve_evidence_turn(turn, norm_quote, turn_texts)
            verified.append({"turn": resolved_turn, "quote": quote.strip()})
    lost_all = original_count > 0 and not verified
    return verified, lost_all


def _validate_axis(raw: Any, corpus: str, turn_texts: Sequence[str]) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ScoreValidationError("axis entry must be an object")
    axis_id = raw.get("id")
    if not isinstance(axis_id, str) or axis_id not in _AXIS_ID_SET:
        raise ScoreValidationError(f"unknown axis id: {axis_id!r}")
    covered = raw.get("covered")
    if not isinstance(covered, bool):
        raise ScoreValidationError(f"axis {axis_id}: covered must be bool")
    score = raw.get("score")
    if covered:
        if not _is_strict_int(score) or score < 1 or score > 5:
            raise ScoreValidationError(f"axis {axis_id}: covered axis score must be int 1..5")
    elif score is not None:
        raise ScoreValidationError(f"axis {axis_id}: uncovered axis score must be null")
    summary = raw.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ScoreValidationError(f"axis {axis_id}: summary must be non-empty string")
    gap = raw.get("gap")
    if not isinstance(gap, str) or not gap.strip():
        raise ScoreValidationError(f"axis {axis_id}: gap must be non-empty string")
    evidence, lost_all = _validate_evidence(raw.get("evidence", []), corpus, turn_texts, axis_id)
    out: dict[str, Any] = {
        "id": axis_id,
        "covered": covered,
        "score": score,
        "summary": summary.strip(),
        "evidence": evidence,
        "gap": gap.strip(),
    }
    if lost_all:
        out["evidence_unverified"] = True
    return out


def _validate_overall(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        raise ScoreValidationError("overall must be an object")
    bar = raw.get("bar")
    if not isinstance(bar, str) or bar not in VALID_OVERALL_BARS:
        raise ScoreValidationError(f"invalid overall.bar: {bar!r}")
    summary = raw.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise ScoreValidationError("overall.summary must be non-empty string")
    return {"bar": bar, "summary": summary.strip()}


def _validate_drills(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list) or len(raw) != 3:
        raise ScoreValidationError("drills must be a list of exactly 3 items")
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ScoreValidationError(f"drill[{idx}] must be an object")
        axis = item.get("axis")
        if not isinstance(axis, str) or axis not in _AXIS_ID_SET:
            raise ScoreValidationError(f"drill[{idx}]: unknown axis {axis!r}")
        title = item.get("title")
        task = item.get("task")
        success = item.get("success")
        minutes = item.get("minutes")
        if not isinstance(title, str) or not title.strip():
            raise ScoreValidationError(f"drill[{idx}]: title must be non-empty string")
        if not isinstance(task, str) or not task.strip():
            raise ScoreValidationError(f"drill[{idx}]: task must be non-empty string")
        if not isinstance(success, str) or not success.strip():
            raise ScoreValidationError(f"drill[{idx}]: success must be non-empty string")
        if not _is_strict_int(minutes) or minutes < 5 or minutes > 60:
            raise ScoreValidationError(f"drill[{idx}]: minutes must be int 5..60")
        out.append(
            {
                "axis": axis,
                "title": title.strip(),
                "task": task.strip(),
                "minutes": minutes,
                "success": success.strip(),
            }
        )
    return out


def parse_and_validate_scorecard(
    raw: str,
    *,
    transcript: Sequence[Mapping[str, Any]],
    notes: str = "",
) -> dict[str, Any]:
    data = extract_json_object(raw)
    raw_axes = data.get("axes")
    if not isinstance(raw_axes, list) or len(raw_axes) != len(SCORECARD_AXIS_IDS):
        raise ScoreValidationError("axes must be a list of exactly 6 items")
    corpus = _build_corpus(transcript, notes)
    turn_texts = [
        _normalize_text(entry["text"]) if isinstance(entry.get("text"), str) else ""
        for entry in transcript
    ]
    by_id: dict[str, dict[str, Any]] = {}
    for entry in raw_axes:
        validated = _validate_axis(entry, corpus, turn_texts)
        aid = validated["id"]
        if aid in by_id:
            raise ScoreValidationError(f"duplicate axis id: {aid!r}")
        by_id[aid] = validated
    missing = [aid for aid in SCORECARD_AXIS_IDS if aid not in by_id]
    if missing:
        raise ScoreValidationError(f"missing axes: {missing}")
    ordered_axes = [by_id[aid] for aid in SCORECARD_AXIS_IDS]
    overall = _validate_overall(data.get("overall"))
    drills = _validate_drills(data.get("drills"))
    covered_scores = [a["score"] for a in ordered_axes if a["covered"] and a["score"] is not None]
    overall_score = round(sum(covered_scores) / len(covered_scores), 1) if covered_scores else None
    return {
        "axes": ordered_axes,
        "overall": overall,
        "overall_score": overall_score,
        "drills": drills,
    }


def _verify_inline_quotes(text: str, user_corpus: str) -> tuple[str, int, int]:
    kept = 0
    dropped = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal kept, dropped
        inner = match.group(1)
        norm = _normalize_text(inner)
        if norm and norm in user_corpus:
            kept += 1
            return match.group(0)
        dropped += 1
        return inner

    cleaned = _QUOTE_RE.sub(_replace, text)
    return cleaned, kept, dropped


def parse_and_validate_written_eval(
    raw: str,
    *,
    transcript: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    data = extract_json_object(raw)
    user_corpus = _build_user_corpus(transcript)
    result: dict[str, Any] = {}
    total_kept = 0
    total_dropped = 0
    for field in WRITTEN_EVAL_FIELDS:
        val = data.get(field)
        if not isinstance(val, str) or not val.strip():
            raise ScoreValidationError(f"field {field!r} must be a non-empty string")
        cleaned, kept, dropped = _verify_inline_quotes(val.strip(), user_corpus)
        result[field] = cleaned
        total_kept += kept
        total_dropped += dropped
    if total_dropped > 0 and total_kept == 0:
        result["evidence_unverified"] = True
    return result

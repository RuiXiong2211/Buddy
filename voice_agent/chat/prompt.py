from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from voice_agent.config.chat import CHARS_PER_TOKEN_ESTIMATE, CHAT_CONTEXT_TOKEN_BUDGET
from voice_agent.metrics.format import (
    METRICS_PLAIN_LANGUAGE_RULE,
    format_delivery_metrics_for_prompt,
)

_MODE_LABELS: dict[str, str] = {
    "system_design": "system design interview",
    "toastmasters": "Toastmasters speech",
}


@dataclass(frozen=True, slots=True)
class ChatPromptResult:
    messages: list[dict[str, str]]
    truncated_context: bool


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + CHARS_PER_TOKEN_ESTIMATE - 1) // CHARS_PER_TOKEN_ESTIMATE)


def _estimate_messages_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    return sum(estimate_tokens(m["content"]) + 6 for m in messages)


def format_mm_ss(ms: int) -> str:
    total_s = max(0, ms // 1000)
    minutes, seconds = divmod(total_s, 60)
    return f"{minutes:02d}:{seconds:02d}"


def build_system_prompt(mode: str) -> str:
    label = _MODE_LABELS.get(mode, mode)
    extra = f" {METRICS_PLAIN_LANGUAGE_RULE}" if mode == "toastmasters" else ""
    return (
        f"You are a direct, rigorous coach reviewing a recorded {label} session. "
        "Answer from the session transcript, the candidate's notes, and the diagram "
        "analysis when present. "
        "Cite specific turn numbers and timestamps in the format [turn n, mm:ss]. "
        "Say plainly when something is not in the transcript, notes, or diagram analysis; "
        "never invent details. "
        "Be direct and specific, with no flattery. Markdown formatting is allowed. "
        "When reviewing the candidate's notes, check them against what was actually said "
        "in the transcript: point out gaps, wrong numbers, things said aloud but never "
        "written down, things written down but never discussed, and interview stages left "
        "empty, and compare against what a strong answer at each stage would contain. "
        "When diagram analysis is present, review the notes and diagram analysis together "
        "against the transcript. "
        "If there are no notes or the diagram analysis is missing or still running, "
        f"say so plainly.{extra}"
    )


def format_transcript_lines(transcript: Sequence[Mapping[str, Any]]) -> list[str]:
    lines: list[str] = []
    for idx, entry in enumerate(transcript, start=1):
        speaker = "Candidate" if entry.get("speaker") == "user" else "Interviewer"
        at_ms = entry.get("at_ms", 0)
        ts = format_mm_ss(at_ms if isinstance(at_ms, int) else 0)
        text = str(entry.get("text", "")).strip()
        suffix = ""
        if entry.get("status") == "interrupted":
            played_ms = entry.get("played_ms")
            if isinstance(played_ms, int) and played_ms >= 0:
                suffix = f" [interrupted at {played_ms / 1000:.1f}s]"
            else:
                suffix = " [interrupted]"
        lines.append(f"[turn {idx}, {ts}] {speaker}: {text}{suffix}")
    return lines


def format_notes_section(notes: str) -> str:
    header = (
        "## Candidate's notes (written during the session)\n"
        "The notes are organised by interview stage "
        "(API and entities, functional requirements, non-functional requirements, "
        "high level design, deep dives)."
    )
    if notes.strip():
        return f"{header}\n\n{notes}"
    return f"{header}\n\nNo notes were written during this session."


def _format_diagram_analysis_section(analysis: Mapping[str, Any] | None) -> str:
    header = "## Diagram analysis (written by a vision model when the session ended)"
    status = str(analysis.get("status", "none")) if isinstance(analysis, Mapping) else "none"
    if status == "done":
        text = str(analysis.get("text", "")).strip() if isinstance(analysis, Mapping) else ""
        if text:
            return f"{header}\n\n{text}"
        return f"{header}\n\nThere is no diagram analysis for this session."
    if status in ("pending", "running"):
        return f"{header}\n\nDiagram analysis is still running."
    return f"{header}\n\nThere is no diagram analysis for this session."


def _render_context_message(
    session: Mapping[str, Any],
    transcript_lines: Sequence[str],
) -> str:
    mode = str(session.get("mode", "system_design"))
    title = str(session.get("title") or session.get("topic") or "Untitled session")
    topic = str(session.get("topic") or "").strip()
    started_at = str(session.get("started_at") or "unknown")
    dur_ms = session.get("active_duration_ms", 0)
    duration = format_mm_ss(dur_ms if isinstance(dur_ms, int) else 0)
    notes = str(session.get("notes") or "")
    analysis = session.get("diagram_analysis")

    meta_lines = [
        f"Session mode: {mode}",
        f"Title: {title}",
    ]
    if topic and topic != title:
        meta_lines.append(f"Topic: {topic}")
    meta_lines.extend(
        [
            f"Date: {started_at}",
            f"Active duration: {duration}",
            "Note: the diagram image itself and the audio are not included; "
            "a text analysis of the diagram is.",
        ]
    )
    transcript_body = (
        "\n".join(transcript_lines) if transcript_lines else "(No transcript recorded.)"
    )
    sections = [
        "\n".join(meta_lines),
        f"## Transcript\n\n{transcript_body}",
        format_notes_section(notes),
        _format_diagram_analysis_section(analysis if isinstance(analysis, Mapping) else None),
    ]
    metrics = session.get("metrics")
    if isinstance(metrics, Mapping) and metrics:
        sections.append(f"## Delivery metrics\n\n{format_delivery_metrics_for_prompt(metrics)}")
    return "\n\n".join(sections)


def trim_middle_lines(lines: Sequence[str], keep_count: int) -> list[str]:
    total = len(lines)
    if keep_count >= total:
        return list(lines)
    if keep_count <= 0:
        return [f"[{total} turns omitted]"]
    head = (keep_count + 1) // 2
    tail = keep_count - head
    omitted = total - head - tail
    if tail > 0:
        return [*lines[:head], f"[{omitted} turns omitted]", *lines[total - tail :]]
    return [*lines[:head], f"[{omitted} turns omitted]"]


def build_chat_prompt(
    session: Mapping[str, Any],
    thread: Sequence[Mapping[str, Any]],
    user_message: str,
    *,
    token_budget: int = CHAT_CONTEXT_TOKEN_BUDGET,
) -> ChatPromptResult:
    mode = str(session.get("mode", "system_design"))
    system_msg = {"role": "system", "content": build_system_prompt(mode)}
    raw_transcript = session.get("transcript")
    transcript_lines = format_transcript_lines(
        raw_transcript if isinstance(raw_transcript, list) else []
    )
    prior: list[dict[str, str]] = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in thread
        if m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str)
    ]
    current_user = {"role": "user", "content": user_message}
    truncated_context = False

    def assemble(lines: Sequence[str], history: Sequence[dict[str, str]]) -> list[dict[str, str]]:
        ctx_msg = {"role": "user", "content": _render_context_message(session, lines)}
        return [system_msg, ctx_msg, *history, current_user]

    messages = assemble(transcript_lines, prior)
    if _estimate_messages_tokens(messages) <= token_budget:
        return ChatPromptResult(messages=messages, truncated_context=False)

    while prior and _estimate_messages_tokens(messages) > token_budget:
        prior.pop(0)
        truncated_context = True
        messages = assemble(transcript_lines, prior)

    if _estimate_messages_tokens(messages) <= token_budget or not transcript_lines:
        return ChatPromptResult(messages=messages, truncated_context=truncated_context)

    lo = 0
    hi = len(transcript_lines) - 1
    best_lines = trim_middle_lines(transcript_lines, 0)
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate_lines = trim_middle_lines(transcript_lines, mid)
        candidate_msgs = assemble(candidate_lines, prior)
        if _estimate_messages_tokens(candidate_msgs) <= token_budget:
            best_lines = candidate_lines
            lo = mid + 1
        else:
            hi = mid - 1
    return ChatPromptResult(
        messages=assemble(best_lines, prior),
        truncated_context=True,
    )

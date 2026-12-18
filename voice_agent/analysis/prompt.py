from collections.abc import Mapping, Sequence
from typing import Any

from voice_agent.chat.prompt import (
    estimate_tokens,
    format_notes_section,
    format_transcript_lines,
    trim_middle_lines,
)
from voice_agent.config.analysis import DIAGRAM_ANALYSIS_CONTEXT_TOKEN_BUDGET

ANALYSIS_SYSTEM_PROMPT = (
    "You review a whiteboard diagram drawn during a system design interview. "
    "Cover these points in plain text using short paragraphs or bullets:\n"
    "- What the diagram shows (components and connections)\n"
    "- How it matches the candidate's notes and what the candidate said "
    "(cite turn numbers in the format [turn n, mm:ss])\n"
    "- Missing pieces for the stated topic (such as cache, queue, database choice, "
    "replication, or failure handling, as relevant)\n"
    "- Unclear or mislabelled parts\n"
    "- Any text in the image read verbatim\n"
    "Be direct with no flattery. Say plainly if the image is empty or unreadable."
)


def _render_analysis_user_text(
    session: Mapping[str, Any],
    transcript_lines: Sequence[str],
    *,
    question: str = "",
) -> str:
    title = str(session.get("title") or session.get("topic") or "Untitled session")
    topic = str(session.get("topic") or "").strip()
    notes = str(session.get("notes") or "")
    header_lines = [f"Topic: {topic or title}"]
    if topic and title != topic:
        header_lines.append(f"Title: {title}")
    transcript_body = (
        "\n".join(transcript_lines) if transcript_lines else "(No transcript recorded.)"
    )
    sections = [
        "\n".join(header_lines),
        format_notes_section(notes),
        f"## Transcript\n\n{transcript_body}",
    ]
    cleaned_question = question.strip()
    if cleaned_question:
        sections.append(f"## User's question\n\n{cleaned_question}")
    return "\n\n".join(sections)


def _estimate_total_tokens(user_text: str) -> int:
    return estimate_tokens(ANALYSIS_SYSTEM_PROMPT) + estimate_tokens(user_text) + 12


def build_analysis_context(
    session: Mapping[str, Any],
    *,
    token_budget: int = DIAGRAM_ANALYSIS_CONTEXT_TOKEN_BUDGET,
    question: str = "",
) -> str:
    raw_transcript = session.get("transcript")
    transcript_lines = format_transcript_lines(
        raw_transcript if isinstance(raw_transcript, list) else []
    )
    rendered = _render_analysis_user_text(session, transcript_lines, question=question)
    if _estimate_total_tokens(rendered) <= token_budget or not transcript_lines:
        return rendered

    lo = 0
    hi = len(transcript_lines) - 1
    best = _render_analysis_user_text(
        session, trim_middle_lines(transcript_lines, 0), question=question
    )
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = _render_analysis_user_text(
            session, trim_middle_lines(transcript_lines, mid), question=question
        )
        if _estimate_total_tokens(candidate) <= token_budget:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


def build_image_review_context(
    session: Mapping[str, Any],
    *,
    question: str = "",
    token_budget: int = DIAGRAM_ANALYSIS_CONTEXT_TOKEN_BUDGET,
) -> str:
    return build_analysis_context(session, token_budget=token_budget, question=question)

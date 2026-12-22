from collections.abc import Mapping, Sequence
from typing import Any

from voice_agent.chat.prompt import (
    estimate_tokens,
    format_mm_ss,
    format_notes_section,
    format_transcript_lines,
    trim_middle_lines,
)
from voice_agent.config.scoring import SCORING_CONTEXT_TOKEN_BUDGET
from voice_agent.metrics.delivery import count_words
from voice_agent.metrics.format import (
    METRICS_PLAIN_LANGUAGE_RULE,
    WRITTEN_NUMBERS_RULE,
    format_delivery_metrics_for_prompt,
)

SCORECARD_AXES: tuple[tuple[str, str], ...] = (
    ("requirements", "Requirements clarity (functional and non-functional constraints)"),
    ("capacity", "Capacity and back-of-the-envelope estimates"),
    ("api_data", "API and data model design"),
    ("scaling", "Scaling, partitioning and reliability"),
    ("tradeoffs", "Tradeoffs and bottleneck analysis"),
    ("communication", "Communication and structure"),
)

SCORECARD_SYSTEM_PROMPT = (
    "You are a strict but fair Staff Engineer scoring a mock system design interview.\n"
    "Score the candidate on exactly these six axes (use the exact axis ids):\n"
    "- requirements: Requirements clarity (functional and non-functional constraints)\n"
    "- capacity: Capacity and back-of-the-envelope estimates\n"
    "- api_data: API and data model design\n"
    "- scaling: Scaling, partitioning and reliability\n"
    "- tradeoffs: Tradeoffs and bottleneck analysis\n"
    "- communication: Communication and structure\n\n"
    "Scoring scale (integers 1 to 5):\n"
    "- 1: not shown or wrong\n"
    "- 3: adequate but shallow or partly wrong\n"
    "- 5: senior-level, specific, with numbers and trade-offs\n\n"
    "Critical rules:\n"
    "- If the candidate never discussed an axis, set covered to false and score to null. "
    "Never invent a score and never penalise silently.\n"
    "- Every evidence item must quote <= 25 words verbatim from a Candidate line or the notes, "
    "never from the interviewer, with its 1-based turn number.\n"
    "- Provide exactly 3 concrete practice drills targeting the weakest covered axes "
    "(or uncovered axes if few were covered), each with a clear task, time-box in minutes "
    "(5 to 60), and measurable success check.\n"
    "- Output ONE JSON object only, with no prose, no markdown fences, and no extra keys:\n"
    '{"axes":[{"id":"requirements|capacity|api_data|scaling|tradeoffs|communication",'
    '"covered":true|false,"score":1-5|null,"summary":"<=2 sentences",'
    '"evidence":[{"turn":1,"quote":"<=25 words verbatim"}],'
    '"gap":"one sentence on what would raise the score"}],'
    '"overall":{"bar":"below|borderline|meets|exceeds","summary":"<=3 sentences"},'
    '"drills":[{"axis":"<axis id>","title":"...","task":"...","minutes":10,"success":"..."}]}'
)

WRITTEN_EVAL_SYSTEM_PROMPT = (
    "You are an experienced Toastmasters evaluator writing a deep post-session written "
    "Commend, Recommend, Commend (CRC) evaluation.\n"
    "Rules:\n"
    "- Write 2 to 4 concrete sentences for each of the five fields.\n"
    "- Quote the speaker's actual words verbatim from the transcript inside double quotes.\n"
    "- Reference the computed delivery metrics numbers exactly as provided; never recompute them.\n"
    f"- {METRICS_PLAIN_LANGUAGE_RULE}\n"
    f"- {WRITTEN_NUMBERS_RULE}\n"
    "- Output ONE JSON object only, with no prose and no markdown fences:\n"
    '{"commend_1":"...","recommend":"...","commend_2":"...","summary":"...","focus_next":"..."}'
)


def count_session_user_words(session: Mapping[str, Any]) -> int:
    transcript = session.get("transcript")
    if not isinstance(transcript, list):
        return 0
    total = 0
    for entry in transcript:
        if isinstance(entry, Mapping) and entry.get("speaker") == "user":
            text = entry.get("text")
            if isinstance(text, str):
                total += count_words(text)
    return total


def _format_diagram_section(analysis: Any) -> str:
    header = "## Diagram analysis"
    if isinstance(analysis, Mapping) and analysis.get("status") == "done":
        text = str(analysis.get("text", "")).strip()
        if text:
            return f"{header}\n\n{text}"
    return f"{header}\n\nNo diagram analysis is available for this session."


def _assemble_scorecard_context(session: Mapping[str, Any], lines: Sequence[str]) -> str:
    topic = str(session.get("topic") or session.get("title") or "Untitled interview")
    dur_ms = session.get("active_duration_ms", 0)
    duration = format_mm_ss(dur_ms if isinstance(dur_ms, int) else 0)
    notes = str(session.get("notes") or "")
    transcript_body = "\n".join(lines) if lines else "(No transcript recorded.)"
    sections = [
        f"Topic: {topic}\nActive duration: {duration}",
        f"## Transcript\n\n{transcript_body}",
        format_notes_section(notes),
        _format_diagram_section(session.get("diagram_analysis")),
    ]
    return "\n\n".join(sections)


def _fit_transcript_to_budget(
    system_prompt: str,
    lines: Sequence[str],
    render_ctx: Any,
    token_budget: int,
) -> list[dict[str, str]]:
    sys_tokens = estimate_tokens(system_prompt) + 6

    def build(candidate_lines: Sequence[str]) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": render_ctx(candidate_lines)},
        ]

    msgs = build(lines)
    if sys_tokens + estimate_tokens(msgs[1]["content"]) + 6 <= token_budget or not lines:
        return msgs
    lo, hi = 0, len(lines) - 1
    best = trim_middle_lines(lines, 0)
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = trim_middle_lines(lines, mid)
        candidate_msgs = build(candidate)
        if sys_tokens + estimate_tokens(candidate_msgs[1]["content"]) + 6 <= token_budget:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return build(best)


def build_scorecard_prompt(
    session: Mapping[str, Any],
    *,
    token_budget: int = SCORING_CONTEXT_TOKEN_BUDGET,
) -> list[dict[str, str]]:
    raw_transcript = session.get("transcript")
    lines = format_transcript_lines(raw_transcript if isinstance(raw_transcript, list) else [])
    return _fit_transcript_to_budget(
        SCORECARD_SYSTEM_PROMPT,
        lines,
        lambda candidate: _assemble_scorecard_context(session, candidate),
        token_budget,
    )


def _spoken_eval_text(session: Mapping[str, Any]) -> str:
    transcript = session.get("transcript")
    if not isinstance(transcript, list):
        return ""
    parts = [
        str(entry.get("text", "")).strip()
        for entry in transcript
        if isinstance(entry, Mapping) and entry.get("speaker") == "agent"
    ]
    return "\n".join(part for part in parts if part)


def _assemble_written_eval_context(session: Mapping[str, Any], lines: Sequence[str]) -> str:
    topic = str(session.get("topic") or session.get("title") or "Toastmasters speech")
    dur_ms = session.get("active_duration_ms", 0)
    duration = format_mm_ss(dur_ms if isinstance(dur_ms, int) else 0)
    transcript_body = "\n".join(lines) if lines else "(No transcript recorded.)"
    metrics = session.get("metrics")
    metrics_body = format_delivery_metrics_for_prompt(
        metrics if isinstance(metrics, Mapping) else None
    )
    spoken = _spoken_eval_text(session)
    spoken_section = (
        f"## Spoken evaluation already given\n\n{spoken}"
        if spoken
        else "## Spoken evaluation already given\n\nNone."
    )
    return "\n\n".join(
        [
            f"Topic: {topic}\nActive duration: {duration}",
            f"## Delivery metrics\n\n{metrics_body}",
            f"## Transcript\n\n{transcript_body}",
            spoken_section,
        ]
    )


def build_written_eval_prompt(
    session: Mapping[str, Any],
    *,
    token_budget: int = SCORING_CONTEXT_TOKEN_BUDGET,
) -> list[dict[str, str]]:
    raw_transcript = session.get("transcript")
    lines = format_transcript_lines(raw_transcript if isinstance(raw_transcript, list) else [])
    return _fit_transcript_to_budget(
        WRITTEN_EVAL_SYSTEM_PROMPT,
        lines,
        lambda candidate: _assemble_written_eval_context(session, candidate),
        token_budget,
    )


def build_repair_prompt(
    messages: Sequence[Mapping[str, str]],
    raw_output: str,
    error: str,
) -> list[dict[str, str]]:
    return [
        *(dict(m) for m in messages),
        {"role": "assistant", "content": raw_output},
        {
            "role": "user",
            "content": (
                f"Your previous output failed validation: {error}. "
                "Return ONLY one valid JSON object matching the required schema, with no prose."
            ),
        },
    ]

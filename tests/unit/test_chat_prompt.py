from typing import Any

import pytest

from voice_agent.chat.prompt import build_chat_prompt, build_system_prompt


def _make_session(
    *,
    mode: str = "system_design",
    notes: str = "",
    diagram_analysis: dict[str, Any] | None = None,
    transcript: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    return {
        "id": "20261210T145448Z-abc123",
        "mode": mode,
        "title": "Design a rate limiter",
        "topic": "Design a rate limiter",
        "started_at": "2026-12-10T14:54:48Z",
        "active_duration_ms": 605000,
        "notes": notes,
        "diagram_analysis": diagram_analysis or {"status": "none"},
        "transcript": transcript
        if transcript is not None
        else [
            {
                "speaker": "agent",
                "text": "Let us design a rate limiter.",
                "status": "final",
                "turn_id": 1,
                "played_ms": 1500,
                "at_ms": 1000,
            },
            {
                "speaker": "user",
                "text": "I would use Redis sliding window counters.",
                "status": "final",
                "turn_id": 1,
                "played_ms": None,
                "at_ms": 12000,
            },
            {
                "speaker": "agent",
                "text": "What happens when Redis fails",
                "status": "interrupted",
                "turn_id": 2,
                "played_ms": 2100,
                "at_ms": 25000,
            },
        ],
    }


@pytest.mark.unit
def test_prompt_includes_system_transcript_notes_and_excludes_prior_thinking() -> None:
    session = _make_session(
        notes="API: POST /check\nNFR: 100k RPS, p99 < 10ms",
        diagram_analysis={"status": "done", "text": "Three boxes: Gateway -> Redis -> DB."},
    )
    thread = [
        {
            "id": "u1",
            "role": "user",
            "content": "First question",
            "thinking": None,
            "thinking_ms": None,
            "created_at": "2026-12-10T15:00:00Z",
            "truncated": False,
        },
        {
            "id": "a1",
            "role": "assistant",
            "content": "First coach answer",
            "thinking": "SECRET_INTERNAL_THINKING_NEVER_SEND",
            "thinking_ms": 1200,
            "created_at": "2026-12-10T15:00:02Z",
            "truncated": False,
        },
    ]

    result = build_chat_prompt(session, thread, "Review my notes")
    assert result.truncated_context is False
    assert len(result.messages) == 5
    sys_msg, ctx_msg, u1, a1, u2 = result.messages

    assert sys_msg["role"] == "system"
    assert "notes" in sys_msg["content"].lower()
    assert "diagram analysis" in sys_msg["content"].lower()

    assert ctx_msg["role"] == "user"
    ctx = ctx_msg["content"]
    assert (
        "the diagram image itself and the audio are not included; a text analysis of the diagram is"
        in ctx.lower()
    )
    assert "[turn 1, 00:01] Interviewer: Let us design a rate limiter." in ctx
    assert "[turn 2, 00:12] Candidate: I would use Redis sliding window counters." in ctx
    assert "[turn 3, 00:25] Interviewer: What happens when Redis fails [interrupted at 2.1s]" in ctx
    assert "## Candidate's notes (written during the session)" in ctx
    assert "API and entities" in ctx
    assert "API: POST /check\nNFR: 100k RPS, p99 < 10ms" in ctx
    assert "## Diagram analysis (written by a vision model when the session ended)" in ctx
    assert "Three boxes: Gateway -> Redis -> DB." in ctx

    assert u1 == {"role": "user", "content": "First question"}
    assert a1 == {"role": "assistant", "content": "First coach answer"}
    assert u2 == {"role": "user", "content": "Review my notes"}
    assert all("SECRET_INTERNAL_THINKING_NEVER_SEND" not in m["content"] for m in result.messages)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("analysis", "expected_phrase"),
    [
        (
            {"status": "done", "text": "Boxes: API -> Kafka -> Worker."},
            "Boxes: API -> Kafka -> Worker.",
        ),
        ({"status": "pending"}, "Diagram analysis is still running."),
        ({"status": "running"}, "Diagram analysis is still running."),
        ({"status": "failed", "error": "oom"}, "There is no diagram analysis for this session."),
        ({"status": "none"}, "There is no diagram analysis for this session."),
    ],
)
def test_prompt_diagram_analysis_states_and_empty_notes(
    analysis: dict[str, Any], expected_phrase: str
) -> None:
    session = _make_session(notes="   ", diagram_analysis=analysis)
    result = build_chat_prompt(session, [], "Check diagram")
    ctx = result.messages[1]["content"]
    assert "## Candidate's notes (written during the session)" in ctx
    assert "No notes were written during this session." in ctx
    assert "## Diagram analysis (written by a vision model when the session ended)" in ctx
    assert expected_phrase in ctx


@pytest.mark.unit
def test_prompt_trims_oldest_thread_first_then_middle_transcript_turns() -> None:
    transcript = [
        {
            "speaker": "user" if i % 2 else "agent",
            "text": f"Turn {i} detailed discussion about distributed consensus and partitioning.",
            "status": "final",
            "turn_id": i,
            "played_ms": None,
            "at_ms": i * 1000,
        }
        for i in range(1, 21)
    ]
    thread = [{"role": "user", "content": f"OLD_MSG_{i} " + ("x" * 200)} for i in range(1, 6)]
    session = _make_session(transcript=transcript)

    res_thread_trim = build_chat_prompt(session, thread, "Latest question", token_budget=700)
    assert res_thread_trim.truncated_context is True
    joined_thread = "\n".join(m["content"] for m in res_thread_trim.messages[2:])
    assert "OLD_MSG_1" not in joined_thread
    assert "Latest question" in res_thread_trim.messages[-1]["content"]

    res_middle_trim = build_chat_prompt(session, thread, "Latest question", token_budget=550)
    assert res_middle_trim.truncated_context is True
    ctx = res_middle_trim.messages[1]["content"]
    assert "turns omitted]" in ctx
    assert "[turn 1, 00:01]" in ctx
    assert "[turn 20, 00:20]" in ctx
    assert build_system_prompt("toastmasters").startswith(
        "You are a direct, rigorous coach reviewing a recorded Toastmasters speech session."
    )

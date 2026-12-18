from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

LIVE_CONTEXT_TOKEN_CAP = 16000
CHARS_PER_TOKEN = 3
TRIMMED_NOTE = "Note: earlier turns of this conversation were summarised away to fit the context."
SUMMARY_PREFIX = "Conversation so far (summary): "
SUMMARY_RESERVE_TOKENS = 450


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN + 1


def stored_turns(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    transcript = record.get("transcript")
    if not isinstance(transcript, list):
        return []
    return [
        dict(turn)
        for turn in transcript
        if isinstance(turn, dict)
        and turn.get("speaker") in ("user", "agent")
        and (turn.get("speaker") != "user" or bool(str(turn.get("text", "")).strip()))
    ]


def history_tokens(system_prompt: str, turns: Sequence[Mapping[str, Any]]) -> int:
    return estimate_tokens(system_prompt) + sum(
        estimate_tokens(str(turn.get("text", ""))) + 2 for turn in turns
    )


def history_start_for_cap(
    system_prompt: str,
    turns: Sequence[Mapping[str, Any]],
    cap: int = LIVE_CONTEXT_TOKEN_CAP,
) -> int:
    budget = cap - estimate_tokens(system_prompt) - estimate_tokens(TRIMMED_NOTE)
    start = len(turns)
    while start > 0:
        cost = estimate_tokens(str(turns[start - 1].get("text", ""))) + 2
        if budget < cost:
            break
        budget -= cost
        start -= 1
    return start


def with_trim_note(system_prompt: str) -> str:
    return f"{system_prompt}\n\n{TRIMMED_NOTE}"


def with_context_summary(system_prompt: str, summary_text: str) -> str:
    return f"{system_prompt}\n\n{SUMMARY_PREFIX}{summary_text.strip()}"


def history_start_for_summary(
    system_prompt: str,
    turns: Sequence[Mapping[str, Any]],
    cap: int = LIVE_CONTEXT_TOKEN_CAP,
    *,
    summary_budget: int = SUMMARY_RESERVE_TOKENS,
) -> int:
    budget = cap - estimate_tokens(system_prompt) - summary_budget
    start = len(turns)
    while start > 0:
        cost = estimate_tokens(str(turns[start - 1].get("text", ""))) + 2
        if budget < cost:
            break
        budget -= cost
        start -= 1
    return start


def is_summary_sufficient(
    system_prompt: str,
    turns: Sequence[Mapping[str, Any]],
    through_turn: int,
    summary_text: str,
    cap: int = LIVE_CONTEXT_TOKEN_CAP,
) -> bool:
    if through_turn <= 0 or through_turn > len(turns) or not summary_text.strip():
        return False
    prompt = with_context_summary(system_prompt, summary_text)
    return history_tokens(prompt, turns[through_turn:]) <= cap


def restored_turn_id(turns: Sequence[Mapping[str, Any]]) -> int:
    ids = [turn["turn_id"] for turn in turns if isinstance(turn.get("turn_id"), int)]
    return max(ids, default=0)


def restored_elapsed_ms(record: Mapping[str, Any], audio_end_ms: int) -> int:
    stored = record.get("active_duration_ms")
    base = stored if isinstance(stored, int) and not isinstance(stored, bool) else 0
    return max(0, base, audio_end_ms)


@dataclass(frozen=True, slots=True)
class ResumeState:
    record: dict[str, Any]
    turns: list[dict[str, Any]]
    elapsed_ms: int
    history_start: int
    context_summary: dict[str, Any] | None = None
    needs_summary: bool = False
    summary_target: int = 0

import asyncio
import time
from collections.abc import Mapping, Sequence
from typing import Any

from voice_agent.config.scoring import (
    DEFAULT_SCORING_MODEL_ID,
    DEFAULT_SCORING_THINKING_TOKENS,
    SCORECARD_MAX_TOKENS,
    SCORECARD_MIN_USER_WORDS,
    SCORING_CONTEXT_TOKEN_BUDGET,
    SCORING_TIMEOUT_S,
    WRITTEN_EVAL_MAX_TOKENS,
)
from voice_agent.models.protocols import LLM
from voice_agent.scoring.parse import (
    ScoreValidationError,
    parse_and_validate_scorecard,
    parse_and_validate_written_eval,
)
from voice_agent.scoring.prompt import (
    build_repair_prompt,
    build_scorecard_prompt,
    build_written_eval_prompt,
    count_session_user_words,
)
from voice_agent.storage.sessions import utc_iso


async def _collect_chat_answer(
    llm: LLM,
    messages: Sequence[Mapping[str, str]],
    *,
    max_thinking_tokens: int,
    max_tokens: int,
    cancel_event: asyncio.Event,
) -> tuple[str, int | None]:
    answer_parts: list[str] = []
    think_start: float | None = None
    think_end: float | None = None
    async for delta in llm.chat_stream(
        messages,
        thinking=True,
        max_thinking_tokens=max_thinking_tokens,
        max_tokens=max_tokens,
        cancel_event=cancel_event,
    ):
        if cancel_event.is_set():
            break
        if delta.kind == "thinking":
            now = time.monotonic()
            if think_start is None:
                think_start = now
            think_end = now
        else:
            if think_start is not None and think_end is None:
                think_end = time.monotonic()
            answer_parts.append(delta.text)
    thinking_ms = (
        max(0, round((think_end - think_start) * 1000))
        if think_start is not None and think_end is not None
        else None
    )
    return "".join(answer_parts), thinking_ms


async def _run_with_one_repair(
    llm: LLM,
    messages: Sequence[Mapping[str, str]],
    *,
    validator: Any,
    max_thinking_tokens: int,
    max_tokens: int,
    timeout_s: float,
    cancel_event: asyncio.Event,
) -> tuple[dict[str, Any], int | None]:
    deadline = time.monotonic() + timeout_s
    raw, thinking_ms = await asyncio.wait_for(
        _collect_chat_answer(
            llm,
            messages,
            max_thinking_tokens=max_thinking_tokens,
            max_tokens=max_tokens,
            cancel_event=cancel_event,
        ),
        timeout=max(0.05, deadline - time.monotonic()),
    )
    try:
        return validator(raw), thinking_ms
    except ScoreValidationError as first_err:
        remaining = deadline - time.monotonic()
        if remaining <= 0.05 or cancel_event.is_set():
            raise
        repair_msgs = build_repair_prompt(messages, raw, str(first_err))
        repaired_raw, repair_think_ms = await asyncio.wait_for(
            _collect_chat_answer(
                llm,
                repair_msgs,
                max_thinking_tokens=max_thinking_tokens,
                max_tokens=max_tokens,
                cancel_event=cancel_event,
            ),
            timeout=remaining,
        )
        total_think = (
            (thinking_ms or 0) + (repair_think_ms or 0)
            if thinking_ms is not None or repair_think_ms is not None
            else None
        )
        return validator(repaired_raw), total_think


async def run_scorecard_job(
    llm: LLM,
    session: Mapping[str, Any],
    *,
    max_thinking_tokens: int = DEFAULT_SCORING_THINKING_TOKENS,
    max_tokens: int = SCORECARD_MAX_TOKENS,
    timeout_s: float = SCORING_TIMEOUT_S,
    token_budget: int = SCORING_CONTEXT_TOKEN_BUDGET,
    cancel_event: asyncio.Event,
) -> dict[str, Any]:
    if count_session_user_words(session) < SCORECARD_MIN_USER_WORDS:
        return {
            "status": "skipped",
            "reason": "Too little was said to score this session",
        }
    messages = build_scorecard_prompt(session, token_budget=token_budget)
    raw_t = session.get("transcript")
    transcript: list[Mapping[str, Any]] = raw_t if isinstance(raw_t, list) else []
    notes = str(session.get("notes") or "")
    parsed, thinking_ms = await _run_with_one_repair(
        llm,
        messages,
        validator=lambda raw: parse_and_validate_scorecard(raw, transcript=transcript, notes=notes),
        max_thinking_tokens=max_thinking_tokens,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
        cancel_event=cancel_event,
    )
    model_name = str(getattr(llm, "model_name", DEFAULT_SCORING_MODEL_ID))
    return {
        "status": "done",
        **parsed,
        "model": model_name,
        "finished_at": utc_iso(),
        "thinking_ms": thinking_ms,
    }


async def run_written_eval_job(
    llm: LLM,
    session: Mapping[str, Any],
    *,
    max_thinking_tokens: int = DEFAULT_SCORING_THINKING_TOKENS,
    max_tokens: int = WRITTEN_EVAL_MAX_TOKENS,
    timeout_s: float = SCORING_TIMEOUT_S,
    token_budget: int = SCORING_CONTEXT_TOKEN_BUDGET,
    cancel_event: asyncio.Event,
) -> dict[str, Any]:
    if count_session_user_words(session) == 0:
        return {
            "status": "skipped",
            "reason": "No speech was recorded to evaluate",
        }
    messages = build_written_eval_prompt(session, token_budget=token_budget)
    raw_t = session.get("transcript")
    transcript: list[Mapping[str, Any]] = raw_t if isinstance(raw_t, list) else []
    parsed, thinking_ms = await _run_with_one_repair(
        llm,
        messages,
        validator=lambda raw: parse_and_validate_written_eval(raw, transcript=transcript),
        max_thinking_tokens=max_thinking_tokens,
        max_tokens=max_tokens,
        timeout_s=timeout_s,
        cancel_event=cancel_event,
    )
    model_name = str(getattr(llm, "model_name", DEFAULT_SCORING_MODEL_ID))
    return {
        "status": "done",
        **parsed,
        "model": model_name,
        "finished_at": utc_iso(),
        "thinking_ms": thinking_ms,
    }

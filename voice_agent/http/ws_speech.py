from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from fastapi import WebSocket

from voice_agent.chat.prompt import estimate_tokens, trim_middle_lines
from voice_agent.config.scoring import SCORING_CONTEXT_TOKEN_BUDGET
from voice_agent.http.ws_helpers import send_ws_error
from voice_agent.metrics.delivery import compute_delivery_metrics
from voice_agent.session.state import SessionState
from voice_agent.session.turn_context import build_spoken_evaluation_instruction

if TYPE_CHECKING:
    from voice_agent.http.ws_session import LiveSession

DEFAULT_SPOKEN_EVAL_MAX_TOKENS = 300
TRIMMED_SPEECH_NOTE = (
    "Note: the middle of this long speech transcript was trimmed to fit the context window."
)


def _estimate_msgs_tokens(messages: Sequence[Mapping[str, str]]) -> int:
    return sum(estimate_tokens(m["content"]) + 6 for m in messages)


def build_spoken_evaluation_prompt(
    *,
    system_prompt: str,
    history: Sequence[Mapping[str, str]],
    metrics: Mapping[str, Any],
    token_budget: int = SCORING_CONTEXT_TOKEN_BUDGET,
) -> tuple[str, list[dict[str, str]] | None, bool]:
    instruction = build_spoken_evaluation_instruction(metrics)
    full_msgs: list[dict[str, str]] = [
        {"role": "system", "content": system_prompt},
        *(dict(item) for item in history),
        {"role": "user", "content": instruction},
    ]
    if _estimate_msgs_tokens(full_msgs) <= token_budget or not history:
        return instruction, None, False
    trimmed_instruction = f"{instruction}\n{TRIMMED_SPEECH_NOTE}"
    lines = [str(item.get("content", "")).strip() for item in history if item.get("content")]

    def _build(candidate_lines: Sequence[str]) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": "\n".join(candidate_lines)},
            {"role": "user", "content": trimmed_instruction},
        ]

    lo, hi = 0, len(lines) - 1
    best = trim_middle_lines(lines, 0)
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = trim_middle_lines(lines, mid)
        if _estimate_msgs_tokens(_build(candidate)) <= token_budget:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return trimmed_instruction, _build(best), True


def start_spoken_evaluation(
    session: "LiveSession",
    metrics: Mapping[str, Any],
    *,
    token_budget: int = SCORING_CONTEXT_TOKEN_BUDGET,
) -> None:
    session.speech_eval_started = True
    instruction, prompt_messages, _trimmed = build_spoken_evaluation_prompt(
        system_prompt=session.mode.system_prompt,
        history=session.controller.history,
        metrics=metrics,
        token_budget=token_budget,
    )
    max_tokens = session.mode.eval_spoken_max_tokens or DEFAULT_SPOKEN_EVAL_MAX_TOKENS

    async def _mark_delivered() -> None:
        session.speech_eval_delivered = True
        if session.recorder is not None:
            await session.recorder.mark_speech_eval_delivered()

    async def _mark_failed() -> None:
        session.speech_eval_started = False

    task = session.controller.start_evaluation_turn(
        instruction,
        max_tokens=max_tokens,
        on_delivered=_mark_delivered,
        on_failed=_mark_failed,
        prompt_messages=prompt_messages,
    )
    if task is None:
        session.speech_eval_started = False


async def resume_spoken_evaluation_if_needed(session: "LiveSession") -> None:
    metrics = session.stored_metrics
    if metrics is None:
        return
    await session.send_json({"type": "speech.metrics", "metrics": metrics})
    if not session.speech_eval_delivered and metrics.get("total_words", 0) > 0:
        await session.controller.wait_for_turn()
        if session.controller.state in (SessionState.PAUSED, SessionState.DISCONNECTED_GRACE):
            await session.controller.resume()
        start_spoken_evaluation(session, metrics)


async def finish_speech(session: "LiveSession", ws: WebSocket) -> None:
    if session.mode.name != "toastmasters":
        await send_ws_error(
            ws,
            "invalid_mode",
            "toastmasters.finish_speech is only valid in toastmasters mode",
            lock=session.send_lock,
        )
        return
    if session.speech_eval_delivered or session.speech_eval_started:
        await session.send_json(
            {"type": "info", "code": "eval_already_given", "message": "Evaluation already given."}
        )
        return
    if session.stored_metrics is not None:
        metrics = session.stored_metrics
        if metrics.get("total_words", 0) == 0:
            await session.send_json(
                {
                    "type": "info",
                    "code": "no_speech",
                    "message": "You did not speak, so there is nothing to evaluate.",
                }
            )
            return
        if session.controller.state in (SessionState.PAUSED, SessionState.DISCONNECTED_GRACE):
            await session.controller.resume()
        start_spoken_evaluation(session, metrics)
        return
    session.speech_eval_started = True
    try:
        if session.audio_queue is not None:
            await session.audio_queue.join()
        await session.controller._speech.flush()
        metrics = compute_delivery_metrics(
            session.controller.utterances,
            session.controller.timekeeper.elapsed_ms,
            mode_config=session.mode_config,
            default_mode_config=session.mode.default_mode_config,
        )
        session.stored_metrics = metrics
        if session.recorder is not None:
            await session.recorder.set_metrics(metrics)
        await session.send_json({"type": "speech.metrics", "metrics": metrics})
        if metrics["total_words"] == 0:
            session.speech_eval_started = False
            await session.send_json(
                {
                    "type": "info",
                    "code": "no_speech",
                    "message": "You did not speak, so there is nothing to evaluate.",
                }
            )
            return
        if session.controller.state in (SessionState.PAUSED, SessionState.DISCONNECTED_GRACE):
            await session.controller.resume()
    except Exception:
        session.speech_eval_started = False
        raise
    start_spoken_evaluation(session, metrics)

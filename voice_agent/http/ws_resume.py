import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from fastapi import WebSocket

from voice_agent.audio.layout import AUDIO_DIRNAME
from voice_agent.audio.mix import plan_timeline
from voice_agent.config.modes import DEFAULT_PERSONA_ID, ModeConfig, PersonaConfig
from voice_agent.http import ws_helpers
from voice_agent.http.ws_helpers import CLOSE_SESSION_NOT_FOUND, mode_with_persona_and_topic
from voice_agent.http.ws_session import LiveSession
from voice_agent.http.ws_speech import start_spoken_evaluation
from voice_agent.session.rehydrate import (
    LIVE_CONTEXT_TOKEN_CAP,
    ResumeState,
    history_start_for_cap,
    history_start_for_summary,
    history_tokens,
    is_summary_sufficient,
    restored_elapsed_ms,
    stored_turns,
)
from voice_agent.session.state import ACTIVE_STATES, InvalidTransitionError, SessionState
from voice_agent.session.summary import parse_context_summary, summarize_turns
from voice_agent.storage.sessions import SessionStore, is_valid_session_id

RESUMABLE_ON_DISK = ("paused", "in_progress")


@dataclass(frozen=True, slots=True)
class ResumePlan:
    mode: ModeConfig
    persona: PersonaConfig
    state: ResumeState


async def refuse_resume(ws: WebSocket) -> None:
    await ws_helpers.send_ws_error(
        ws, "session_not_found", "no matching session to resume", recoverable=False
    )
    await ws.close(code=CLOSE_SESSION_NOT_FOUND, reason="session_not_found")


async def load_resumable_record(store: SessionStore, session_id: object) -> dict[str, Any] | None:
    if not isinstance(session_id, str) or not is_valid_session_id(session_id):
        return None
    if await asyncio.to_thread(store.read_status, session_id) not in RESUMABLE_ON_DISK:
        return None
    await asyncio.to_thread(store.recover_session, session_id)
    record = await asyncio.to_thread(store.get_session, session_id)
    return record if record is not None and record["resumable"] else None


def _audio_end_ms(store: SessionStore, session_id: str) -> int:
    return plan_timeline(store.sessions_dir / session_id / AUDIO_DIRNAME).duration_ms


async def plan_resume(
    store: SessionStore,
    record: dict[str, Any],
    modes: Mapping[str, ModeConfig],
    personas: Mapping[str, PersonaConfig],
) -> ResumePlan | None:
    base = modes.get(record["mode"])
    persona = personas.get(record.get("persona", DEFAULT_PERSONA_ID))
    persona = persona or personas.get(DEFAULT_PERSONA_ID)
    if base is None or persona is None:
        return None
    mode = mode_with_persona_and_topic(
        base, persona, record.get("topic"), record.get("mode_config")
    )
    turns = stored_turns(record)
    existing = parse_context_summary(record.get("context_summary"))
    over_cap = history_tokens(mode.system_prompt, turns) > LIVE_CONTEXT_TOKEN_CAP
    start = 0
    needs_summary = False
    summary_target = 0
    active_summary: dict[str, Any] | None = None
    if over_cap:
        if existing is not None and is_summary_sufficient(
            mode.system_prompt, turns, existing.through_turn, existing.text, LIVE_CONTEXT_TOKEN_CAP
        ):
            start = existing.through_turn
            active_summary = existing.to_dict()
        else:
            start = history_start_for_cap(mode.system_prompt, turns, LIVE_CONTEXT_TOKEN_CAP)
            summary_target = history_start_for_summary(
                mode.system_prompt, turns, LIVE_CONTEXT_TOKEN_CAP
            )
            if existing is not None and summary_target <= existing.through_turn:
                summary_target = min(len(turns), existing.through_turn + 1)
            active_summary = None if existing is None else existing.to_dict()
            needs_summary = summary_target > 0
    audio_end = await asyncio.to_thread(_audio_end_ms, store, record["id"])
    state = ResumeState(
        record,
        turns,
        restored_elapsed_ms(record, audio_end),
        start,
        context_summary=active_summary,
        needs_summary=needs_summary,
        summary_target=summary_target,
    )
    return ResumePlan(mode, persona, state)


def restoring_message(session: LiveSession, status: str) -> dict[str, Any]:
    return {
        "type": "session.restoring",
        "status": status,
        "turns": len(session.controller.utterances),
        "history_tokens": history_tokens(
            session.controller.system_prompt,
            [{"text": m["content"]} for m in session.controller.history],
        ),
        "speech_ended": session.stored_metrics is not None,
        "speech_eval_delivered": session.speech_eval_delivered,
    }


async def _best_effort(session: LiveSession, payload: dict[str, Any]) -> None:
    with contextlib.suppress(Exception):
        await session.send_json(payload)


async def _pause_after_failure(session: LiveSession) -> None:
    if session.controller.state not in ACTIVE_STATES:
        return
    with contextlib.suppress(InvalidTransitionError):
        await session.stop_audio_worker()
        await session.controller.pause()


async def _watch_rehydrate(session: LiveSession, task: asyncio.Task[bool]) -> None:
    await asyncio.wait((task,))
    ok = not task.cancelled() and task.exception() is None and task.result()
    session.restoring = False
    if not ok and not task.cancelled():
        await _pause_after_failure(session)
    await _best_effort(session, restoring_message(session, "ready" if ok else "failed"))


def _make_resume_summarizer(
    session: LiveSession,
) -> Callable[[asyncio.Event], Awaitable[None]] | None:
    resume = session.resume_state
    if resume is None or not resume.needs_summary or resume.summary_target <= 0:
        return None
    turns = resume.turns
    target = resume.summary_target
    fallback = max(1, resume.history_start)
    existing = parse_context_summary(resume.context_summary)
    if existing is not None and existing.through_turn < target:
        slice_turns = turns[existing.through_turn : target]
        prev_text: str | None = existing.text
    else:
        slice_turns = turns[:target]
        prev_text = None

    async def _summarize(cancel: asyncio.Event) -> None:
        summary = await summarize_turns(
            session.controller.llm,
            slice_turns,
            through_turn=target,
            previous_summary=prev_text,
            cancel_event=cancel,
        )
        if cancel.is_set():
            return
        if summary is not None:
            session.controller.apply_context_summary(summary)
            if session.recorder is not None:
                await session.recorder.set_context_summary(summary.to_dict())
            return
        session.controller.apply_trim_fallback(fallback)

    return _summarize


async def start_rehydrated(session: LiveSession, *, low_power: bool) -> None:
    if session.audio is not None:
        enabled = await asyncio.to_thread(session.audio.start, resume=True)
        if enabled and session.recorder is not None:
            session.recorder.set_audio_recording(True)
    await session.send_welcome(state=str(SessionState.ACTIVE_LISTENING), low_power=low_power)
    await session.send_json(restoring_message(session, "restoring"))
    await session.controller.resume()
    task = await session.controller.rehydrate_kv(before_prefill=_make_resume_summarizer(session))
    watcher = asyncio.create_task(_watch_rehydrate(session, task))
    session.background.add(watcher)
    watcher.add_done_callback(session.background.discard)
    metrics = session.stored_metrics
    if metrics is None:
        return
    await session.send_json({"type": "speech.metrics", "metrics": metrics})
    if not session.speech_eval_delivered:
        start_spoken_evaluation(session, metrics)


async def prepare_rehydrate(
    ws: WebSocket,
    msg: Mapping[str, Any],
    models: Any,
    store: SessionStore | None,
    modes: Mapping[str, ModeConfig],
    personas: Mapping[str, PersonaConfig],
) -> ResumePlan | None:
    record = None if store is None else await load_resumable_record(store, msg.get("session_id"))
    plan = (
        None
        if store is None or record is None
        else await plan_resume(store, record, modes, personas)
    )
    if plan is None:
        await refuse_resume(ws)
        return None
    if not ws_helpers.tts_supports_voice(models.tts, plan.persona.voice):
        await ws_helpers.reject_hello(
            ws, "voice_unavailable", "the persona voice is not available locally"
        )
        return None
    return plan

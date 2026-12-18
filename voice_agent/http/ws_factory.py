import asyncio
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from fastapi import WebSocket

from voice_agent.audio.layout import AUDIO_DIRNAME
from voice_agent.audio.session_audio import SessionAudioWriter
from voice_agent.config.modes import ModeConfig, PersonaConfig
from voice_agent.http.ws_session import LiveSession, SessionModels
from voice_agent.metrics.delivery import resolve_target_thresholds
from voice_agent.protocol.codec import AudioFrame
from voice_agent.session.controller import TurnController, WatchdogConfig
from voice_agent.session.latency import TurnLatencyLogger
from voice_agent.session.rehydrate import ResumeState, restored_turn_id
from voice_agent.session.summary import ContextSummary, parse_context_summary
from voice_agent.session.timekeeper import SignalName, Timekeeper
from voice_agent.storage.recorder import SessionRecorder
from voice_agent.storage.sessions import SessionStore, generate_session_id


def mark_rehydrated(session: LiveSession, resume: ResumeState) -> None:
    session.rehydrate = session.restoring = True
    session.resume_state = resume
    session.utterance_seq = len(resume.turns)
    delivered = resume.record.get("speech_eval_delivered") is True
    session.speech_eval_started = session.speech_eval_delivered = delivered
    metrics = resume.record.get("metrics")
    if isinstance(metrics, dict) and metrics.get("total_words", 0) > 0:
        session.stored_metrics = dict(metrics)


def build_live_session(
    *,
    ws: WebSocket,
    msg: Mapping[str, Any],
    mode: ModeConfig,
    persona: PersonaConfig,
    topic: str | None,
    mode_cfg: dict[str, Any],
    models: SessionModels,
    store: SessionStore | None,
    watchdogs: WatchdogConfig | None,
    clock: Callable[[], float],
    latency_log_path: Path | None,
    resume: ResumeState | None = None,
) -> LiveSession:
    session_id = generate_session_id() if resume is None else resume.record["id"]
    latency_logger = TurnLatencyLogger(latency_log_path, session_id=session_id)
    holder: list[LiveSession] = []

    async def on_event(ev: dict[str, Any]) -> None:
        await holder[0].on_controller_event(ev)

    async def on_audio(frame: AudioFrame) -> None:
        await holder[0].on_controller_audio_down(frame)

    async def on_context_summary(summary: ContextSummary) -> None:
        if holder and holder[0].recorder is not None:
            await holder[0].recorder.set_context_summary(summary.to_dict())

    thresholds: list[tuple[SignalName, int]] = []
    if mode.name == "toastmasters":
        t = resolve_target_thresholds(mode_cfg, mode.default_mode_config)
        thresholds = [
            ("green", t["green"]),
            ("yellow", t["yellow"]),
            ("red", t["red"]),
            ("overtime", t["overtime"]),
        ]
    timekeeper = Timekeeper(
        wrap_up_at_s=mode.wrap_up_at_s,
        target_s=mode.target_s,
        thresholds=thresholds,
        clock=clock,
        initial_elapsed_ms=0 if resume is None else resume.elapsed_ms,
    )
    controller = TurnController(
        mode=mode,
        timekeeper=timekeeper,
        vad=models.vad,
        streaming_stt=models.streaming_stt,
        final_stt=models.final_stt,
        llm=models.llm,
        tts=models.tts,
        headphones=bool(msg.get("headphones", False)),
        watchdogs=watchdogs,
        clock=clock,
        on_event=on_event,
        on_audio_down=on_audio,
        on_turn_latency=latency_logger.record,
        on_context_summary=on_context_summary,
    )
    if resume is not None:
        existing_summary = (
            None if resume.needs_summary else parse_context_summary(resume.context_summary)
        )
        controller.restore_conversation(
            resume.turns,
            resume.history_start,
            context_summary=existing_summary,
            trimmed_fallback=resume.needs_summary and resume.history_start > 0,
        )
        controller.turn_id = restored_turn_id(resume.turns)
    recorder: SessionRecorder | None = None
    audio: SessionAudioWriter | None = None
    if store is not None:
        audio = SessionAudioWriter(
            store.sessions_dir / session_id / AUDIO_DIRNAME,
            warn=lambda payload: holder[0].emit_warning(payload),
            loop=asyncio.get_running_loop(),
        )

        async def emit_warning(payload: dict[str, Any]) -> None:
            await holder[0].send_json(payload)

        async def close_audio() -> Mapping[str, Any] | None:
            return await asyncio.to_thread(audio.close) if audio is not None else None

        recorder = SessionRecorder(
            store=store,
            session_id=session_id,
            mode=mode.name,
            topic=topic,
            persona=persona.id,
            mode_config=mode_cfg,
            get_elapsed_ms=lambda: controller.timekeeper.elapsed_ms,
            on_warning=emit_warning,
            audio_closer=close_audio,
        )
        if resume is not None:
            recorder.adopt(resume.record)
    raw_client_id = msg.get("client_id")
    session = LiveSession(
        session_id=session_id,
        mode=mode,
        controller=controller,
        latency_logger=latency_logger,
        ws=ws,
        send_lock=asyncio.Lock(),
        recorder=recorder,
        audio=audio,
        client_id=raw_client_id if isinstance(raw_client_id, str) else None,
        persona_id=persona.id,
        mode_config=mode_cfg,
    )
    if resume is not None:
        mark_rehydrated(session, resume)
    holder.append(session)
    return session

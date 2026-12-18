import asyncio
import contextlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol

from fastapi import WebSocket

from voice_agent.audio.session_audio import SessionAudioWriter
from voice_agent.config.modes import DEFAULT_PERSONA_ID, ModeConfig
from voice_agent.http.ws_helpers import (
    CLOSE_PROTOCOL_ERROR,
    CLOSE_SESSION_BUSY,
    CLOSE_SESSION_NOT_FOUND,
    CLOSE_TOPIC_REPEAT,
    CLOSE_WARMING_UP,
    LOW_POWER_WARNING,
    extract_mode_config,
    extract_topic,
    is_strict_int,
    mode_with_persona,
    mode_with_persona_and_topic,
    mode_with_topic,
    receive_hello_message,
    reject_hello,
    resolve_persona,
    send_ws_error,
    tts_supports_voice,
)
from voice_agent.http.ws_speech import finish_speech, resume_spoken_evaluation_if_needed
from voice_agent.models.protocols import LLM, TTS, VAD, FinalSTT, StreamingSTT
from voice_agent.protocol.codec import MSG_AUDIO_UP, AudioFrame, decode_frame, encode_frame
from voice_agent.session.controller import TurnController
from voice_agent.session.latency import TurnLatencyLogger
from voice_agent.session.state import ACTIVE_STATES, SessionState
from voice_agent.storage.recorder import SessionRecorder

__all__ = [
    "CLOSE_PROTOCOL_ERROR",
    "CLOSE_SESSION_BUSY",
    "CLOSE_SESSION_NOT_FOUND",
    "CLOSE_TOPIC_REPEAT",
    "CLOSE_WARMING_UP",
    "LOW_POWER_WARNING",
    "SEQUENCED_EVENTS",
    "LiveSession",
    "SessionModels",
    "extract_mode_config",
    "extract_topic",
    "is_strict_int",
    "mode_with_persona",
    "mode_with_persona_and_topic",
    "mode_with_topic",
    "receive_hello_message",
    "reject_hello",
    "resolve_persona",
    "send_ws_error",
    "tts_supports_voice",
]

SEQUENCED_EVENTS = frozenset(
    (
        "session.state",
        "transcript.final",
        "tts.stop",
        "timer.signal",
        "summary.rolling",
        "summary.final",
    )
)


class SessionModels(Protocol):
    vad: VAD
    streaming_stt: StreamingSTT
    final_stt: FinalSTT
    llm: LLM
    tts: TTS


@dataclass(slots=True)
class LiveSession:
    session_id: str
    mode: ModeConfig
    controller: TurnController
    latency_logger: TurnLatencyLogger
    ws: WebSocket | None
    send_lock: asyncio.Lock
    recorder: SessionRecorder | None = None
    audio: SessionAudioWriter | None = None
    client_id: str | None = None
    persona_id: str = DEFAULT_PERSONA_ID
    mode_config: dict[str, Any] = field(default_factory=dict)
    restoring: bool = False
    rehydrate: bool = False
    resume_state: Any = None
    stored_metrics: dict[str, Any] | None = None
    speech_eval_started: bool = False
    speech_eval_delivered: bool = False
    server_seq: int = 0
    utterance_seq: int = 0
    last_audio_seq: int = 0
    last_ctrl_seq: int = 0
    grace_task: asyncio.Task[None] | None = None
    audio_queue: asyncio.Queue[tuple[bytes, int]] | None = None
    audio_task: asyncio.Task[None] | None = None
    background: set[asyncio.Task[None]] = field(default_factory=set)

    def start_audio_worker(self) -> None:
        if self.audio_queue is None:
            self.audio_queue = asyncio.Queue()
        if self.audio_task is not None and not self.audio_task.done():
            return
        q = self.audio_queue

        async def _consume() -> None:
            while True:
                pcm, arrived_ms = await q.get()
                try:
                    self.record_user_audio(pcm, arrived_ms)
                    await self.controller.handle_audio_up(pcm)
                finally:
                    q.task_done()

        self.audio_task = asyncio.create_task(_consume())

    async def stop_audio_worker(self) -> None:
        if self.audio_queue is not None:
            while not self.audio_queue.empty():
                with contextlib.suppress(asyncio.QueueEmpty):
                    self.audio_queue.get_nowait()
                    self.audio_queue.task_done()
        task = self.audio_task
        self.audio_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    @property
    def attached(self) -> bool:
        return self.ws is not None

    def next_server_seq(self) -> int:
        self.server_seq += 1
        return self.server_seq

    def next_utterance_id(self) -> str:
        self.utterance_seq += 1
        return f"{self.session_id}:{self.utterance_seq}"

    def cancel_grace_timer(self) -> None:
        if self.grace_task is not None and not self.grace_task.done():
            self.grace_task.cancel()
        self.grace_task = None

    async def close_for_delete(self, *, release_recorder: bool = True) -> None:
        self.cancel_grace_timer()
        await self.stop_audio_worker()
        await self.controller.close()
        if release_recorder and self.recorder is not None:
            await self.recorder.release()

    async def send_json(self, payload: dict[str, Any]) -> None:
        async with self.send_lock:
            ws = self.ws
            if ws is None:
                raise RuntimeError("websocket disconnected")
            try:
                await ws.send_text(json.dumps(payload))
            except Exception:
                if self.ws is ws:
                    self.ws = None
                raise

    async def send_audio(self, frame: AudioFrame) -> None:
        raw = encode_frame(frame)
        async with self.send_lock:
            ws = self.ws
            if ws is None:
                raise RuntimeError("websocket disconnected")
            try:
                await ws.send_bytes(raw)
            except Exception:
                if self.ws is ws:
                    self.ws = None
                raise

    def record_user_audio(self, pcm: bytes, arrived_ms: int) -> None:
        if self.audio is not None and self.controller.state in ACTIVE_STATES:
            self.audio.write_user(pcm, arrived_ms)

    def emit_warning(self, payload: dict[str, Any]) -> None:
        task = asyncio.get_running_loop().create_task(self._send_warning(payload))
        self.background.add(task)
        task.add_done_callback(self.background.discard)

    async def _send_warning(self, payload: dict[str, Any]) -> None:
        with contextlib.suppress(Exception):
            await self.send_json(payload)

    def annotate_audio(self, event: dict[str, Any]) -> None:
        if self.audio is None:
            return
        ev_type = event.get("type")
        if ev_type == "tts.stop":
            self.audio.note_agent_stop()
        elif ev_type == "session.state" and event.get("state") in (
            "paused",
            "disconnected_grace",
            "ended",
        ):
            self.audio.rotate()
        elif ev_type == "transcript.final":
            event.update(self._transcript_audio_span(event))

    def _transcript_audio_span(self, event: dict[str, Any]) -> dict[str, int]:
        assert self.audio is not None
        if event.get("speaker") == "agent":
            turn_id, played = event.get("turn_id"), event.get("played_ms")
            if event.get("status") == "interrupted" and is_strict_int(turn_id):
                self.audio.mark_played(turn_id, played if is_strict_int(played) else 0)
            span = self.audio.turn_span(turn_id) if is_strict_int(turn_id) else None
        else:
            end = self.audio.user_end_ms()
            length = self.controller._speech.last_utterance_ms
            span = None if end is None else (max(0, end - length), end)
        return {} if span is None else {"audio_start_ms": span[0], "audio_end_ms": span[1]}

    async def on_controller_event(self, event: dict[str, Any]) -> None:
        outbound = dict(event)
        self.annotate_audio(outbound)
        ev_type = outbound.get("type")
        if ev_type in SEQUENCED_EVENTS:
            outbound.setdefault("seq", self.next_server_seq())
        if ev_type == "transcript.final":
            outbound.setdefault("utterance_id", self.next_utterance_id())
            outbound.setdefault("session_start_ms", self.controller.timekeeper.elapsed_ms)
        if self.recorder is not None:
            await self.recorder.handle_event(outbound, defer_warning=True)
        if self.ws is None:
            return
        await self.send_json(outbound)
        if self.recorder is not None:
            await self.recorder.flush_pending_warning()

    async def on_controller_audio_down(self, frame: AudioFrame) -> None:
        await self.send_audio(frame)
        if self.audio is not None and frame.pcm:
            self.audio.write_agent(
                frame.pcm, self.controller.timekeeper.elapsed_ms, frame.turn_id, frame.ts_ms
            )

    async def send_welcome(self, *, state: str, low_power: bool) -> None:
        warnings = [dict(LOW_POWER_WARNING)] if low_power else []
        refusal = None if self.audio is None else self.audio.refusal
        if refusal is not None:
            warnings.append(dict(refusal))
        await self.send_json(
            {
                "type": "session.welcome",
                "session_id": self.session_id,
                "mode": self.mode.name,
                "persona": self.persona_id,
                "state": state,
                "server_seq": self.server_seq,
                "last_acked_client_seq": self.last_audio_seq,
                "session_ms": self.controller.timekeeper.elapsed_ms,
                "restoring": self.restoring,
                "warnings": warnings,
            }
        )
        if low_power:
            await self.send_json(
                {
                    "type": "warning",
                    "code": LOW_POWER_WARNING["code"],
                    "message": LOW_POWER_WARNING["message"],
                    "recoverable": True,
                }
            )
        if refusal is not None:
            await self.send_json(dict(refusal))
        if self.recorder is not None:
            await self.recorder.flush_pending_warning()

    async def send_welcome_and_start(self, *, is_resume: bool, low_power: bool) -> None:
        if not is_resume and self.audio is not None:
            enabled = await asyncio.to_thread(self.audio.start)
            if self.recorder is not None:
                self.recorder.set_audio_recording(enabled)
        if not is_resume and self.recorder is not None:
            await self.recorder.start(defer_warning=True)
        state_after = (
            str(SessionState.ACTIVE_LISTENING)
            if not is_resume or self.controller.state == SessionState.DISCONNECTED_GRACE
            else str(self.controller.state)
        )
        await self.send_welcome(state=state_after, low_power=low_power)
        if not is_resume:
            await self.controller.start()
            self.controller.start_opening_turn()
            return
        if self.controller.state == SessionState.DISCONNECTED_GRACE:
            await self.controller.reconnect()
            await resume_spoken_evaluation_if_needed(self)
            return
        await self.emit_current_state()
        if self.stored_metrics is not None:
            await resume_spoken_evaluation_if_needed(self)

    async def emit_current_state(self) -> None:
        await self.on_controller_event(
            {
                "type": "session.state",
                "state": str(self.controller.state),
                "session_ms": self.controller.timekeeper.elapsed_ms,
                "turn_id": self.controller.turn_id,
                "mode": self.mode.name,
            }
        )

    async def handle_playback_ack(self, ws: WebSocket, msg: Mapping[str, Any]) -> None:
        turn_id = msg.get("turn_id")
        played_ms = msg.get("played_ms")
        last_chunk_idx = msg.get("last_chunk_idx")
        end_of_turn = bool(msg.get("end_of_turn", False))
        if (
            not is_strict_int(turn_id)
            or not is_strict_int(played_ms)
            or (last_chunk_idx is not None and not is_strict_int(last_chunk_idx))
        ):
            await send_ws_error(
                ws, "bad_message", "invalid tts.playback_ack fields", lock=self.send_lock
            )
            return
        self.controller.submit_playback_ack(
            turn_id, played_ms, last_chunk_idx, end_of_turn=end_of_turn
        )

    async def handle_finish_speech(self, ws: WebSocket) -> None:
        await finish_speech(self, ws)

    async def handle_binary(self, ws: WebSocket, raw: bytes) -> None:
        try:
            frame = decode_frame(raw)
        except ValueError as exc:
            await send_ws_error(ws, "bad_frame", str(exc), lock=self.send_lock)
            return
        if frame.msg_type != MSG_AUDIO_UP or frame.sample_rate != 16000:
            await send_ws_error(
                ws, "bad_frame", "expected 16kHz AUDIO_UP frame", lock=self.send_lock
            )
            return
        if frame.seq > 0:
            if frame.seq <= self.last_audio_seq:
                return
            self.last_audio_seq = frame.seq
        self.start_audio_worker()
        assert self.audio_queue is not None
        self.audio_queue.put_nowait((frame.pcm, self.controller.timekeeper.elapsed_ms))

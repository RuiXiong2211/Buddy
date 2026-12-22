import asyncio
import contextlib
import logging
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from fastapi import WebSocket
from starlette.websockets import WebSocketDisconnect

from voice_agent.config.modes import ModeConfig, PersonaConfig, load_personas
from voice_agent.http import ws_helpers
from voice_agent.http.ws_factory import build_live_session
from voice_agent.http.ws_helpers import (
    CLOSE_PROTOCOL_ERROR,
    CLOSE_SESSION_BUSY,
    CLOSE_SESSION_NOT_FOUND,
    CLOSE_TOPIC_REPEAT,
    CLOSE_WARMING_UP,
    LOW_POWER_WARNING,
    ready_close_reason,
)
from voice_agent.http.ws_resume import prepare_rehydrate, refuse_resume, start_rehydrated
from voice_agent.http.ws_session import LiveSession, SessionModels

__all__ = [
    "CLOSE_PROTOCOL_ERROR",
    "CLOSE_SESSION_BUSY",
    "CLOSE_SESSION_NOT_FOUND",
    "CLOSE_TOPIC_REPEAT",
    "CLOSE_WARMING_UP",
    "LOW_POWER_WARNING",
    "SessionModels",
    "WebSocketSessionManager",
]
from voice_agent.session.controller import TurnController, WatchdogConfig
from voice_agent.session.state import ACTIVE_STATES, InvalidTransitionError, SessionState
from voice_agent.session.turn_context import SendError
from voice_agent.storage.sessions import SessionStore
from voice_agent.topics.repeat import find_used_topic_match

logger = logging.getLogger(__name__)


class WebSocketSessionManager:
    def __init__(
        self,
        *,
        modes: Mapping[str, ModeConfig],
        get_models: Callable[[], SessionModels | None],
        is_ready: Callable[[], bool] = lambda: True,
        is_low_power_mode: Callable[[], bool] = lambda: False,
        grace_timeout_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        watchdogs: WatchdogConfig | None = None,
        latency_log_path: Path | None = None,
        session_store: SessionStore | None = None,
        on_session_ended: Callable[[str], Any] | None = None,
        personas: Mapping[str, PersonaConfig] | None = None,
        get_ready_reason: Callable[[], str | None] = lambda: None,
        on_activity: Callable[[], None] | None = None,
    ) -> None:
        self._modes, self._get_models = modes, get_models
        self._personas = load_personas() if personas is None else personas
        self._is_ready, self._is_low_power_mode = is_ready, is_low_power_mode
        self._get_ready_reason, self._on_activity = get_ready_reason, on_activity
        self._grace_timeout_s, self._clock = grace_timeout_s, clock
        self._watchdogs, self._latency_log_path = watchdogs, latency_log_path
        self._session_store, self._on_session_ended = session_store, on_session_ended
        self._attach_lock, self._connecting, self._release_lock = (
            asyncio.Lock(),
            False,
            asyncio.Lock(),
        )
        self._active: LiveSession | None = None

    @property
    def is_connecting(self) -> bool:
        return self._connecting

    @property
    def active_session_id(self) -> str | None:
        if self._active is None or self._active.controller.state == SessionState.ENDED:
            return None
        return self._active.session_id

    @property
    def active_controller(self) -> TurnController | None:
        return None if self._active is None else self._active.controller

    async def _close_existing_inactive(self) -> None:
        async with self._release_lock:
            old = self._active
            if old is None:
                return
            await old.close_for_delete(release_recorder=False)
            await self._release(old)
            self._active = None

    async def _release(self, session: LiveSession) -> None:
        if session.recorder is None:
            return
        if await session.recorder.release() == "abandoned":
            self._notify_session_ended(session.session_id)

    async def _create_new_session(
        self, ws: WebSocket, msg: Mapping[str, Any], models: SessionModels
    ) -> LiveSession | None:
        base_mode = ws_helpers.resolve_base_mode(msg, self._modes)
        if base_mode is None:
            await ws_helpers.reject_hello(
                ws, "invalid_mode", "unknown session mode", recoverable=False
            )
            return None
        persona = ws_helpers.resolve_persona(msg, self._personas)
        if persona is None:
            await ws_helpers.reject_hello(
                ws, "invalid_persona", "unknown persona", recoverable=True
            )
            return None
        if not ws_helpers.tts_supports_voice(models.tts, persona.voice):
            msg_text = (
                f"voice {persona.voice!r} for persona {persona.id!r} is not available locally"
            )
            await ws_helpers.reject_hello(ws, "voice_unavailable", msg_text, recoverable=True)
            return None
        topic, mode_cfg = ws_helpers.extract_topic(msg), ws_helpers.extract_mode_config(msg)
        mode = ws_helpers.mode_with_persona_and_topic(base_mode, persona, topic, mode_cfg)
        may_repeat = ws_helpers.allows_topic_repeat(mode_cfg)
        if topic and self._session_store is not None and not may_repeat:
            match = await asyncio.to_thread(
                find_used_topic_match, self._session_store, mode.name, topic
            )
            if match is not None:
                await ws_helpers.reject_hello(
                    ws,
                    "topic_repeat",
                    f"You already did this topic ({match['matched_title']}). Pick a different one.",
                    close_code=CLOSE_TOPIC_REPEAT,
                    recoverable=True,
                )
                return None
        await self._close_existing_inactive()
        await ws_helpers.reset_shared_models(models)
        self._active = build_live_session(
            ws=ws,
            msg=msg,
            mode=mode,
            persona=persona,
            topic=topic,
            mode_cfg=mode_cfg,
            models=models,
            store=self._session_store,
            watchdogs=self._watchdogs,
            clock=self._clock,
            latency_log_path=self._latency_log_path,
        )
        return self._active

    async def _attach_resume_session(
        self, ws: WebSocket, msg: Mapping[str, Any], models: SessionModels
    ) -> LiveSession | None:
        async with self._release_lock:
            session = self._active
        requested_id = msg.get("session_id")
        if session is None or requested_id != session.session_id:
            return await self._rehydrate_session(ws, msg, models)
        if session.controller.state == SessionState.ENDED:
            await refuse_resume(ws)
            return None
        session.cancel_grace_timer()
        raw_client_id = msg.get("client_id")
        if isinstance(raw_client_id, str) and raw_client_id != session.client_id:
            session.client_id = raw_client_id
            session.last_ctrl_seq = 0
        session.ws = ws
        session.controller.handle_hello(msg)
        return session

    async def _rehydrate_session(
        self, ws: WebSocket, msg: Mapping[str, Any], models: SessionModels
    ) -> LiveSession | None:
        plan = await prepare_rehydrate(
            ws, msg, models, self._session_store, self._modes, self._personas
        )
        if plan is None:
            return None
        await self._close_existing_inactive()
        await ws_helpers.reset_shared_models(models)
        self._active = build_live_session(
            ws=ws,
            msg=msg,
            mode=plan.mode,
            persona=plan.persona,
            topic=plan.state.record.get("topic") or None,
            mode_cfg=plan.state.record.get("mode_config") or {},
            models=models,
            store=self._session_store,
            watchdogs=self._watchdogs,
            clock=self._clock,
            latency_log_path=self._latency_log_path,
            resume=plan.state,
        )
        return self._active

    async def _handle_text(self, session: LiveSession, ws: WebSocket, text: str) -> bool:
        msg = await ws_helpers.parse_text_message(ws, text, session.send_lock)
        if msg is None:
            return True
        ctrl_seq = msg.get("ctrl_seq")
        if ws_helpers.is_strict_int(ctrl_seq) and ctrl_seq > 0:
            if ctrl_seq <= session.last_ctrl_seq:
                return True
            session.last_ctrl_seq = ctrl_seq
        msg_type = msg["type"]
        if msg_type == "ping":
            await session.send_json({"type": "pong", "wall_ts_ms": msg.get("wall_ts_ms")})
            return True
        if msg_type == "tts.playback_ack":
            await session.handle_playback_ack(ws, msg)
            return True
        if msg_type in ("session.pause", "session.resume", "session.end"):
            return await self._handle_lifecycle(session, ws, msg_type)
        if msg_type == "toastmasters.finish_speech":
            await session.handle_finish_speech(ws)
            return True
        if msg_type in ("ack", "pong", "client.device_changed", "client.audio_gap"):
            return True
        logger.warning("unknown ws message %r for session %s", msg_type, session.session_id)
        await ws_helpers.send_ws_error(
            ws, "unknown_message", f"unknown message type: {msg_type}", lock=session.send_lock
        )
        return True

    async def _handle_lifecycle(self, session: LiveSession, ws: WebSocket, msg_type: str) -> bool:
        try:
            if msg_type == "session.pause":
                await session.stop_audio_worker()
                if session.controller.state == SessionState.PAUSED:
                    await session.emit_current_state()
                    return True
                await session.controller.pause()
                return True
            if msg_type == "session.resume":
                await session.controller.resume()
                return True
            await session.stop_audio_worker()
            await session.controller.end()
        except InvalidTransitionError as exc:
            await ws_helpers.send_ws_error(ws, "invalid_state", str(exc), lock=session.send_lock)
            return True
        session.cancel_grace_timer()
        session.ws = None
        if self._active is session:
            self._active = None
        self._notify_session_ended(session.session_id)
        with contextlib.suppress(Exception):
            await ws.close(code=1000, reason="session_ended")
        return False

    def _touch_activity(self) -> None:
        if self._on_activity is not None:
            with contextlib.suppress(Exception):
                self._on_activity()

    def _notify_session_ended(self, session_id: str) -> None:
        self._touch_activity()
        if self._on_session_ended is not None:
            with contextlib.suppress(Exception):
                self._on_session_ended(session_id)

    async def _expire_locked(self, session: LiveSession) -> None:
        if session.ws is not None or self._active is not session:
            return
        if session.controller.state == SessionState.DISCONNECTED_GRACE:
            await session.controller.grace_expired()
        elif session.controller.state != SessionState.PAUSED:
            return
        if session.ws is not None:
            return
        await session.controller.close()
        await self._release(session)
        self._active = None
        self._touch_activity()

    def _start_grace_timer(self, session: LiveSession) -> None:
        session.cancel_grace_timer()

        async def _expire() -> None:
            try:
                await asyncio.sleep(self._grace_timeout_s)
                async with self._release_lock:
                    await self._expire_locked(session)
            except asyncio.CancelledError:
                return
            except Exception:
                logger.exception("grace expiry failed for session %s", session.session_id)

        session.grace_task = asyncio.create_task(_expire())

    async def _on_disconnect(self, session: LiveSession, ws: WebSocket) -> None:
        if session.ws is ws:
            session.ws = None
        state = session.controller.state
        if state == SessionState.ENDED:
            if self._active is session:
                self._active = None
            self._notify_session_ended(session.session_id)
            await session.stop_audio_worker()
            return
        await session.stop_audio_worker()
        if state in ACTIVE_STATES:
            await session.controller.disconnect()
        if state in ACTIVE_STATES or state == SessionState.PAUSED:
            self._start_grace_timer(session)

    async def handle_websocket(self, websocket: WebSocket) -> None:
        await websocket.accept()
        if not self._is_ready() or self._get_models() is None:
            await websocket.close(
                code=CLOSE_WARMING_UP, reason=ready_close_reason(self._get_ready_reason())
            )
            return
        async with self._attach_lock:
            if self._connecting or (self._active is not None and self._active.attached):
                await websocket.close(code=CLOSE_SESSION_BUSY, reason="session_busy")
                return
            self._connecting = True
        self._touch_activity()
        session: LiveSession | None = None
        try:
            hello = await ws_helpers.receive_hello_message(websocket)
            if hello is None:
                return
            is_resume = hello.get("mode") == "resume"
            models = self._get_models()
            if models is None:
                await websocket.close(
                    code=CLOSE_WARMING_UP, reason=ready_close_reason(self._get_ready_reason())
                )
                return
            session = (
                await self._attach_resume_session(websocket, hello, models)
                if is_resume
                else await self._create_new_session(websocket, hello, models)
            )
            if session is None:
                return
            if session.rehydrate:
                session.rehydrate = False
                await start_rehydrated(session, low_power=self._is_low_power_mode())
            else:
                await session.send_welcome_and_start(
                    is_resume=is_resume, low_power=self._is_low_power_mode()
                )
        except (WebSocketDisconnect, SendError, RuntimeError):
            if session is not None:
                await self._on_disconnect(session, websocket)
            return
        finally:
            self._connecting = False
        ended_cleanly = False
        try:
            while True:
                raw = await websocket.receive()
                if raw.get("type") == "websocket.disconnect":
                    return
                if raw.get("bytes") is not None:
                    await session.handle_binary(websocket, raw["bytes"])
                elif raw.get("text") is not None:
                    if not await self._handle_text(session, websocket, raw["text"]):
                        ended_cleanly = True
                        return
        except (WebSocketDisconnect, SendError, RuntimeError):
            return
        except Exception:
            logger.exception("websocket receive loop failed for session %s", session.session_id)
            return
        finally:
            if not ended_cleanly:
                await self._on_disconnect(session, websocket)

    async def release_for_delete(self, session_id: str) -> bool:
        async with self._attach_lock:
            if self._connecting:
                return False
            async with self._release_lock:
                old = self._active
                if old is None or old.session_id != session_id:
                    return True
                if old.attached:
                    return False
                await old.close_for_delete()
                self._active = None
                return True

    async def shutdown(self) -> None:
        await self._close_existing_inactive()

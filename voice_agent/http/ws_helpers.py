import asyncio
import contextlib
import json
from collections.abc import Mapping
from dataclasses import replace
from typing import Any, TypeGuard

from fastapi import WebSocket

from voice_agent.config.modes import DEFAULT_PERSONA_ID, ModeConfig, PersonaConfig
from voice_agent.models.protocols import TTS
from voice_agent.session.drill import mode_with_drill

CLOSE_PROTOCOL_ERROR = 4002
CLOSE_WARMING_UP = 4003
CLOSE_SESSION_NOT_FOUND = 4004
CLOSE_TOPIC_REPEAT = 4008
CLOSE_SESSION_BUSY = 4009

LOW_POWER_WARNING = {
    "code": "low_power_mode",
    "message": "Low Power Mode is enabled; disable with: sudo pmset -c lowpowermode 0",
    "recoverable": True,
}


def mode_with_persona(mode: ModeConfig, persona: PersonaConfig | None) -> ModeConfig:
    if persona is None:
        return mode
    prompt = (
        f"{mode.system_prompt}\n\n{persona.style_prompt}"
        if persona.style_prompt
        else mode.system_prompt
    )
    return replace(mode, system_prompt=prompt, tts_voice=persona.voice, tts_speed=persona.speed)


def mode_with_topic(mode: ModeConfig, topic: str | None) -> ModeConfig:
    if not topic or not topic.strip():
        return mode
    prompt = f"{mode.system_prompt}\n\nInterview topic: {topic.strip()}"
    return replace(mode, system_prompt=prompt)


def mode_with_persona_and_topic(
    mode: ModeConfig,
    persona: PersonaConfig | None,
    topic: str | None,
    mode_cfg: Mapping[str, Any] | None = None,
) -> ModeConfig:
    return mode_with_topic(mode_with_persona(mode_with_drill(mode, mode_cfg), persona), topic)


def allows_topic_repeat(mode_cfg: Mapping[str, Any]) -> bool:
    return mode_cfg.get("allow_repeat") is True


def resolve_persona(
    msg: Mapping[str, Any], personas: Mapping[str, PersonaConfig]
) -> PersonaConfig | None:
    raw = msg.get("persona")
    if raw is None:
        return personas.get(DEFAULT_PERSONA_ID)
    if not isinstance(raw, str):
        return None
    return personas.get(raw.strip())


def tts_supports_voice(tts: TTS, voice: str) -> bool:
    checker = getattr(tts, "has_voice", None)
    return True if not callable(checker) else bool(checker(voice))


async def reject_hello(
    ws: WebSocket,
    code: str,
    message: str,
    *,
    close_code: int = CLOSE_PROTOCOL_ERROR,
    recoverable: bool = True,
) -> None:
    await send_ws_error(ws, code, message, recoverable=recoverable)
    await ws.close(code=close_code, reason=code)


def extract_topic(msg: Mapping[str, Any]) -> str | None:
    raw_topic = msg.get("topic")
    if isinstance(raw_topic, str) and raw_topic.strip():
        return raw_topic.strip()
    mode_cfg = msg.get("mode_config")
    if isinstance(mode_cfg, Mapping):
        nested = mode_cfg.get("topic")
        if isinstance(nested, str) and nested.strip():
            return nested.strip()
    return None


def extract_mode_config(msg: Mapping[str, Any]) -> dict[str, Any]:
    raw = msg.get("mode_config")
    return dict(raw) if isinstance(raw, Mapping) else {}


def ready_close_reason(reason: str | None) -> str:
    if reason in ("models_unloaded", "models_loading", "models_unloading"):
        return reason
    return "server_warming_up"


async def parse_text_message(ws: WebSocket, text: str, lock: asyncio.Lock) -> dict[str, Any] | None:
    try:
        msg = json.loads(text)
    except json.JSONDecodeError:
        await send_ws_error(ws, "bad_message", "invalid JSON", lock=lock)
        return None
    if not isinstance(msg, dict) or not isinstance(msg.get("type"), str):
        await send_ws_error(ws, "bad_message", "missing message type", lock=lock)
        return None
    return msg


async def reset_shared_models(models: Any) -> None:
    models.vad.reset()
    await models.streaming_stt.reset()
    await models.llm.reset()


def is_strict_int(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


async def send_ws_error(
    ws: WebSocket,
    code: str,
    message: str,
    *,
    recoverable: bool = True,
    lock: asyncio.Lock | None = None,
) -> None:
    payload = json.dumps(
        {"type": "error", "code": code, "message": message, "recoverable": recoverable}
    )
    with contextlib.suppress(Exception):
        if lock is None:
            await ws.send_text(payload)
        else:
            async with lock:
                await ws.send_text(payload)


async def receive_hello_message(ws: WebSocket) -> dict[str, Any] | None:
    raw = await ws.receive()
    if raw.get("type") == "websocket.disconnect":
        return None
    text = raw.get("text")
    if not isinstance(text, str):
        await send_ws_error(
            ws, "bad_hello", "first frame must be session.hello JSON", recoverable=False
        )
        await ws.close(code=CLOSE_PROTOCOL_ERROR, reason="bad_hello")
        return None
    try:
        msg = json.loads(text)
    except json.JSONDecodeError:
        await send_ws_error(ws, "bad_hello", "invalid JSON in hello", recoverable=False)
        await ws.close(code=CLOSE_PROTOCOL_ERROR, reason="bad_hello")
        return None
    if not isinstance(msg, dict) or msg.get("type") != "session.hello":
        await send_ws_error(ws, "bad_hello", "expected session.hello", recoverable=False)
        await ws.close(code=CLOSE_PROTOCOL_ERROR, reason="bad_hello")
        return None
    return msg


def resolve_base_mode(msg: Mapping[str, Any], modes: Mapping[str, ModeConfig]) -> ModeConfig | None:
    raw_mode = msg.get("mode")
    if raw_mode == "new" or raw_mode is None:
        name = msg.get("session_mode") or "system_design"
    elif isinstance(raw_mode, str) and raw_mode in modes:
        name = raw_mode
    else:
        return None
    return modes[name] if isinstance(name, str) and name in modes else None

import asyncio
import io
import logging
import wave
from collections.abc import Callable, Mapping
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response

from voice_agent.config.modes import PersonaConfig
from voice_agent.http.chat_api import ChatCoordinator
from voice_agent.http.models_api import not_ready_payload
from voice_agent.http.ws_session import tts_supports_voice
from voice_agent.models.protocols import TTS

logger = logging.getLogger(__name__)

PREVIEW_SAMPLE_RATE = 24000
PREVIEW_TEXTS: Mapping[str, str] = {
    "neutral": "Let us walk through your architecture. How would you define the core API?",
    "strict": "Be specific. What is your peak write throughput and where is the bottleneck?",
    "encouraging": (
        "That is a solid starting point. Building on that, how should we handle failover?"
    ),
}
DEFAULT_PREVIEW_TEXT = "Hello, let us start your practice session."
DEFAULT_PREVIEW_DIR = Path(__file__).resolve().parents[1] / "assets" / "voice_previews"


def preview_filename(persona: PersonaConfig) -> str:
    return f"{persona.id}_{persona.voice}_{persona.speed}.wav"


def pcm16_to_wav(pcm: bytes, *, sample_rate: int = PREVIEW_SAMPLE_RATE) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm)
    return buf.getvalue()


def register_personas_routes(
    app: FastAPI,
    *,
    personas: Mapping[str, PersonaConfig],
    get_tts: Callable[[], TTS | None],
    is_ready: Callable[[], bool],
    get_live_session_id: Callable[[], str | None],
    coordinator: ChatCoordinator | None = None,
    get_ready_reason: Callable[[], str | None] = lambda: None,
    on_activity: Callable[[], None] | None = None,
    preview_dir: Path | None = DEFAULT_PREVIEW_DIR,
) -> None:
    @app.post("/api/personas/{persona_id}/preview")
    async def preview_persona(persona_id: str) -> Response:
        persona = personas.get(persona_id)
        if persona is None:
            return JSONResponse(
                {"code": "unknown_persona", "detail": "unknown persona"}, status_code=404
            )
        if preview_dir is not None:
            preview_path = preview_dir / preview_filename(persona)
            if preview_path.is_file():
                return Response(content=preview_path.read_bytes(), media_type="audio/wav")
        tts = get_tts()
        if not is_ready() or tts is None:
            return JSONResponse(not_ready_payload(get_ready_reason()), status_code=503)
        if get_live_session_id() is not None:
            return JSONResponse(
                {
                    "code": "live_session",
                    "message": "Voice preview is unavailable while a voice session is live.",
                },
                status_code=409,
            )
        if not tts_supports_voice(tts, persona.voice):
            return JSONResponse(
                {
                    "code": "voice_unavailable",
                    "message": f"Voice {persona.voice!r} is not available locally.",
                },
                status_code=503,
            )
        cancel_event = asyncio.Event()
        if coordinator is not None and not coordinator.try_acquire(cancel_event):
            return JSONResponse(
                {
                    "code": "chat_busy",
                    "message": "Another model request is already running.",
                },
                status_code=409,
            )
        if on_activity is not None:
            on_activity()
        text = PREVIEW_TEXTS.get(persona.id, DEFAULT_PREVIEW_TEXT)
        try:
            chunks: list[bytes] = []
            async for chunk in tts.synthesize(
                text,
                cancel_event=cancel_event,
                voice=persona.voice,
                speed=persona.speed,
            ):
                chunks.append(chunk)
            wav_bytes = pcm16_to_wav(b"".join(chunks), sample_rate=PREVIEW_SAMPLE_RATE)
            return Response(content=wav_bytes, media_type="audio/wav")
        except Exception as exc:
            logger.exception("persona voice preview failed for %s: %s", persona_id, exc)
            return JSONResponse(
                {"code": "preview_failed", "message": "Voice preview failed."},
                status_code=500,
            )
        finally:
            cancel_event.set()
            if coordinator is not None:
                coordinator.release(cancel_event)
            if on_activity is not None:
                on_activity()

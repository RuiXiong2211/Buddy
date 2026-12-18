import asyncio
from collections.abc import AsyncIterator, Collection, Iterator
from pathlib import Path
from typing import Any

import numpy as np

from voice_agent.gpu_worker import PRIORITY_NORMAL, GpuWorker
from voice_agent.models._hf import resolve_local_model_path

KOKORO_MODEL_ID = "mlx-community/Kokoro-82M-bf16"
DEFAULT_VOICE = "af_heart"
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_CHUNK_MS = 40


def load_kokoro_model(model_id: str = KOKORO_MODEL_ID) -> Any:
    from mlx_audio.tts.utils import load_model

    path = resolve_local_model_path(model_id, use_mlx_audio_patterns=True)
    return load_model(path)


def _load_kokoro_with_path(model_id: str = KOKORO_MODEL_ID) -> tuple[Any, Path]:
    from mlx_audio.tts.utils import load_model

    path = resolve_local_model_path(model_id, use_mlx_audio_patterns=True)
    return load_model(path), path


def _lang_code_for_voice(voice: str, default: str) -> str:
    if voice and voice[0] in ("a", "b"):
        return voice[0]
    return default


def float32_to_pcm16(audio: Any) -> bytes:
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    clipped = np.clip(arr, -1.0, 1.0)
    return np.rint(clipped * 32767.0).astype("<i2").tobytes()


class KokoroTTS:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        model: Any | None = None,
        model_id: str = KOKORO_MODEL_ID,
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
        lang_code: str = "a",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_ms: int = DEFAULT_CHUNK_MS,
        model_path: Path | None = None,
        available_voices: Collection[str] | None = None,
    ) -> None:
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be positive")
        self._worker = worker
        if model is None:
            loaded_model, loaded_path = _load_kokoro_with_path(model_id)
            self._model = loaded_model
            self._model_path: Path | None = loaded_path if model_path is None else model_path
        else:
            self._model = model
            self._model_path = model_path
        self._available_voices = (
            frozenset(available_voices) if available_voices is not None else None
        )
        self.voice = voice
        self.speed = speed
        self.lang_code = lang_code
        self.sample_rate = sample_rate
        self.chunk_ms = chunk_ms
        self._chunk_bytes = max(2, ((sample_rate * chunk_ms) // 1000) * 2)

    def has_voice(self, voice: str) -> bool:
        if self._available_voices is not None:
            return voice in self._available_voices
        if self._model_path is None:
            return True
        return (self._model_path / "voices" / f"{voice}.safetensors").is_file()

    @classmethod
    async def create(
        cls,
        worker: GpuWorker,
        *,
        model_id: str = KOKORO_MODEL_ID,
        voice: str = DEFAULT_VOICE,
        speed: float = 1.0,
        lang_code: str = "a",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_ms: int = DEFAULT_CHUNK_MS,
    ) -> "KokoroTTS":
        model, model_path = await worker.run_long(PRIORITY_NORMAL, _load_kokoro_with_path, model_id)
        return cls(
            worker,
            model=model,
            model_id=model_id,
            voice=voice,
            speed=speed,
            lang_code=lang_code,
            sample_rate=sample_rate,
            chunk_ms=chunk_ms,
            model_path=model_path,
        )

    def _start_sync(
        self,
        text: str,
        cancel_event: asyncio.Event,
        voice: str,
        speed: float,
        lang_code: str,
    ) -> Iterator[Any] | None:
        if cancel_event.is_set():
            return None
        return iter(
            self._model.generate(
                text=text,
                voice=voice,
                speed=speed,
                lang_code=lang_code,
            )
        )

    def _next_segment_sync(self, gen: Iterator[Any], cancel_event: asyncio.Event) -> bytes | None:
        if cancel_event.is_set():
            return None
        try:
            result = next(gen)
        except StopIteration:
            return None
        audio = getattr(result, "audio", result)
        return float32_to_pcm16(audio)

    @staticmethod
    def _close_gen_sync(gen: Iterator[Any]) -> None:
        close = getattr(gen, "close", None)
        if callable(close):
            close()

    async def synthesize(
        self,
        text: str,
        *,
        cancel_event: asyncio.Event,
        voice: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[bytes]:
        cleaned = text.strip()
        if not cleaned or cancel_event.is_set():
            return
        eff_voice = self.voice if voice is None else voice
        eff_speed = self.speed if speed is None else speed
        eff_lang = _lang_code_for_voice(eff_voice, self.lang_code)
        gen = await self._worker.run(
            self._start_sync, cleaned, cancel_event, eff_voice, eff_speed, eff_lang
        )
        if gen is None:
            return
        try:
            while not cancel_event.is_set():
                pcm = await self._worker.run(self._next_segment_sync, gen, cancel_event)
                if pcm is None:
                    return
                for offset in range(0, len(pcm), self._chunk_bytes):
                    if cancel_event.is_set():
                        return
                    chunk = pcm[offset : offset + self._chunk_bytes]
                    if chunk:
                        yield chunk
        finally:
            if not self._worker.is_closed:
                await self._worker.run(self._close_gen_sync, gen)

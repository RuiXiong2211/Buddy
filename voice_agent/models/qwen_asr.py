import logging
from functools import partial
from typing import Any

import numpy as np

from voice_agent.gpu_worker import DEFAULT_STALL_S, PRIORITY_STT, GpuWorker
from voice_agent.models._hf import resolve_local_model_path
from voice_agent.models.filler import normalize_filled_pauses

logger = logging.getLogger(__name__)

QWEN_ASR_MODEL_ID = "mlx-community/Qwen3-ASR-1.7B-8bit"
DEFAULT_LANGUAGE = "English"
SAMPLE_RATE = 16000
WARM_UP_SECONDS = 0.5
STALL_BASE_S = 10.0
STALL_PER_AUDIO_S = 2.0
STALL_CAP_S = 120.0


def asr_stall_limit_s(audio_seconds: float, default_s: float) -> float:
    scaled = min(STALL_CAP_S, STALL_BASE_S + STALL_PER_AUDIO_S * audio_seconds)
    return max(default_s, scaled)


def load_qwen_asr_model(model_id: str = QWEN_ASR_MODEL_ID) -> Any:
    from mlx_audio.stt import load

    path = resolve_local_model_path(model_id, use_mlx_audio_patterns=True)
    return load(path)


def _pcm16_to_float32(pcm_16k: bytes) -> np.ndarray:
    if len(pcm_16k) % 2 != 0:
        raise ValueError(f"PCM byte length must be even, got {len(pcm_16k)}")
    if not pcm_16k:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(pcm_16k, dtype="<i2").astype(np.float32) / 32768.0


def _extract_text(result: Any) -> str:
    if result is None:
        return ""
    text = getattr(result, "text", result)
    return text if isinstance(text, str) else str(text)


class QwenFinalSTT:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        model: Any | None = None,
        model_id: str = QWEN_ASR_MODEL_ID,
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        self._worker = worker
        self._model = load_qwen_asr_model(model_id) if model is None else model
        self._language = language

    @classmethod
    async def create(
        cls,
        worker: GpuWorker,
        *,
        model_id: str = QWEN_ASR_MODEL_ID,
        language: str = DEFAULT_LANGUAGE,
    ) -> "QwenFinalSTT":
        model = await worker.run_long(PRIORITY_STT, load_qwen_asr_model, model_id)
        return cls(worker, model=model, model_id=model_id, language=language)

    def _transcribe_sync(
        self,
        pcm_16k: bytes,
        hotwords: tuple[str, ...],
        fallback_text: str,
    ) -> str:
        audio = _pcm16_to_float32(pcm_16k)
        if audio.size == 0:
            return normalize_filled_pauses(fallback_text).strip() if fallback_text else ""
        try:
            hotword_list = list(hotwords) if hotwords else None
            result = self._model.generate(
                audio,
                language=self._language,
                hotwords=hotword_list,
            )
            cleaned = normalize_filled_pauses(_extract_text(result)).strip()
            if cleaned:
                return cleaned
            logger.warning("Qwen3-ASR returned empty transcript; falling back to streaming text")
        except Exception:
            logger.exception("Qwen3-ASR decode failed; falling back to streaming text")
        return normalize_filled_pauses(fallback_text).strip() if fallback_text else ""

    def _warm_up_sync(self) -> None:
        silence = np.zeros(int(SAMPLE_RATE * WARM_UP_SECONDS), dtype=np.float32)
        self._model.generate(silence, language=self._language, hotwords=None)

    async def warm_up(self) -> None:
        try:
            await self._worker.run_job(
                PRIORITY_STT, self._warm_up_sync, label="qwen_asr.warm_up", long_job=True
            )
        except Exception:
            logger.warning("Qwen3-ASR warm-up failed; continuing without it", exc_info=True)

    async def transcribe(
        self,
        pcm_16k: bytes,
        hotwords: tuple[str, ...] = (),
        *,
        fallback_text: str = "",
    ) -> str:
        audio_seconds = len(pcm_16k) / 2 / SAMPLE_RATE
        default_s = self._worker.stall_limit_s or DEFAULT_STALL_S
        return await self._worker.run_job(
            PRIORITY_STT,
            partial(self._transcribe_sync, pcm_16k, hotwords, fallback_text),
            label="qwen_asr.transcribe",
            stall_limit_s=asr_stall_limit_s(audio_seconds, default_s),
        )

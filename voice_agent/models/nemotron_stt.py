from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from voice_agent.gpu_worker import PRIORITY_STT, GpuWorker
from voice_agent.models._hf import resolve_local_model_path
from voice_agent.models.protocols import StreamingPartial, WordTiming

NEMOTRON_MODEL_ID = "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit"
DEFAULT_DELAY_MS = 320
DEFAULT_LANGUAGE = "en-US"
DEFAULT_LEFT_CONTEXT = 56
ENCODER_FRAME_MS = 80
SAMPLE_RATE = 16000


@dataclass(frozen=True, slots=True)
class _TokenPiece:
    text: str
    start_ms: int
    end_ms: int


def default_att_context_size(delay_ms: int = DEFAULT_DELAY_MS) -> tuple[int, int]:
    right = max(0, delay_ms // ENCODER_FRAME_MS - 1)
    return (DEFAULT_LEFT_CONTEXT, right)


def load_nemotron_model(model_id: str = NEMOTRON_MODEL_ID) -> Any:
    from mlx_audio.stt import load

    path = resolve_local_model_path(model_id, use_mlx_audio_patterns=True)
    return load(path)


def pcm16_to_float32(pcm_16k: bytes) -> np.ndarray:
    if len(pcm_16k) % 2 != 0:
        raise ValueError(f"PCM byte length must be even, got {len(pcm_16k)}")
    if not pcm_16k:
        return np.empty(0, dtype=np.float32)
    return np.frombuffer(pcm_16k, dtype="<i2").astype(np.float32) / 32768.0


def group_aligned_tokens(
    tokens: Sequence[_TokenPiece],
    *,
    base_ms: int,
) -> tuple[str, tuple[WordTiming, ...]]:
    pieces: list[list[Any]] = []
    raw_parts: list[str] = []
    for tok in tokens:
        text = tok.text.replace("\u2581", " ")
        raw_parts.append(text)
        s_ms = base_ms + tok.start_ms
        e_ms = base_ms + tok.end_ms
        if pieces and not text.startswith(" "):
            pieces[-1][0] += text
            pieces[-1][2] = max(pieces[-1][2], e_ms)
            continue
        pieces.append([text, s_ms, e_ms])
    timings: list[WordTiming] = []
    for raw_word, s_ms, e_ms in pieces:
        word = raw_word.strip()
        if not word:
            continue
        if timings:
            prev = timings[-1]
            s_ms = max(s_ms, prev.s_ms)
            e_ms = max(e_ms, s_ms, prev.e_ms)
        else:
            s_ms = max(0, s_ms)
            e_ms = max(s_ms, e_ms)
        timings.append(WordTiming(w=word, s_ms=s_ms, e_ms=e_ms))
    full_text = " ".join("".join(raw_parts).split())
    return full_text, tuple(timings)


class _AlignedNemotronStream:
    def __init__(self, model: Any, language: str, att_context_size: tuple[int, int]) -> None:
        from mlx_audio.stt.models.nemotron_asr.audio import StreamingLogMelSpectrogram
        from mlx_audio.stt.models.nemotron_asr.rnnt import GreedyDecoderState
        from mlx_audio.stt.models.nemotron_asr.streaming import ConformerStreamingState

        self._model = model
        self._language = language
        self._frontend = StreamingLogMelSpectrogram(model.preprocessor_config)
        first_chunk_mel: int | None = None
        if getattr(model, "model_type", None) == "nemotron_asr_streaming":
            factor = model.encoder_config.subsampling_factor
            first_chunk_mel = 1 + factor * att_context_size[1]
        self._encoder = ConformerStreamingState(
            model.encoder,
            att_context_size=list(att_context_size),
            first_chunk_mel=first_chunk_mel,
        )
        self._decoder = GreedyDecoderState(model)
        self._global_frame = 0

    def feed(self, samples: np.ndarray, *, rel_ms: int) -> list[_TokenPiece]:
        del rel_ms
        if samples.size == 0:
            return []
        import mlx.core as mx

        mel = self._frontend.push(mx.array(samples, dtype=mx.float32), final=False)
        return self._decode_mel(mel, final=False)

    def finalize(self, *, rel_ms: int) -> list[_TokenPiece]:
        del rel_ms
        if not self._frontend.total_samples:
            return []
        import mlx.core as mx

        mel = self._frontend.push(mx.zeros((0,), dtype=mx.float32), final=True)
        return self._decode_mel(mel, final=True)

    def _decode_mel(self, mel: Any, *, final: bool) -> list[_TokenPiece]:
        pieces: list[_TokenPiece] = []
        for encoded in self._encoder.push(mel, final=final):
            prompted = self._model.apply_prompt(encoded, self._language)
            self._encoder.materialize(prompted)
            tokens = self._decoder.decode(prompted, self._global_frame)
            self._global_frame += prompted.shape[1]
            for tok in tokens:
                start_ms = round(float(tok.start) * 1000)
                end_ms = round(float(tok.end) * 1000)
                pieces.append(_TokenPiece(text=tok.text, start_ms=start_ms, end_ms=end_ms))
        return pieces


class _SessionWrapperStream:
    def __init__(self, model: Any, delay_ms: int, language: str) -> None:
        self._session = model.create_streaming_session(
            transcription_delay_ms=delay_ms,
            language=language,
        )
        self._closed = False

    def _drain(self, rel_ms: int) -> list[_TokenPiece]:
        pieces: list[_TokenPiece] = []
        while True:
            deltas = self._session.step(max_decode_tokens=64)
            if not deltas:
                break
            for delta in deltas:
                pieces.append(_TokenPiece(text=delta, start_ms=rel_ms, end_ms=rel_ms))
        return pieces

    def feed(self, samples: np.ndarray, *, rel_ms: int) -> list[_TokenPiece]:
        if samples.size == 0 or self._closed:
            return []
        self._session.feed(samples)
        return self._drain(rel_ms)

    def finalize(self, *, rel_ms: int) -> list[_TokenPiece]:
        if self._closed:
            return []
        self._closed = True
        self._session.close()
        pieces: list[_TokenPiece] = []
        while not self._session.done:
            deltas = self._session.step(max_decode_tokens=64)
            for delta in deltas:
                pieces.append(_TokenPiece(text=delta, start_ms=rel_ms, end_ms=rel_ms))
        return pieces


def _default_stream_factory(
    model: Any,
    delay_ms: int,
    language: str,
    att_context_size: tuple[int, int],
) -> Any:
    if hasattr(model, "preprocessor_config") and hasattr(model, "encoder"):
        return _AlignedNemotronStream(model, language, att_context_size)
    return _SessionWrapperStream(model, delay_ms, language)


class NemotronStreamingSTT:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        model: Any | None = None,
        model_id: str = NEMOTRON_MODEL_ID,
        transcription_delay_ms: int = DEFAULT_DELAY_MS,
        language: str = DEFAULT_LANGUAGE,
        att_context_size: tuple[int, int] | None = None,
        stream_factory: Callable[[Any, int, str, tuple[int, int]], Any] | None = None,
    ) -> None:
        self._worker = worker
        self._model = load_nemotron_model(model_id) if model is None else model
        self._delay_ms = transcription_delay_ms
        self._language = language
        self._att_context_size = (
            default_att_context_size(transcription_delay_ms)
            if att_context_size is None
            else att_context_size
        )
        self._stream_factory = _default_stream_factory if stream_factory is None else stream_factory
        self._stream: Any | None = None
        self._base_ms: int | None = None
        self._total_samples = 0
        self._tokens: list[_TokenPiece] = []

    @classmethod
    async def create(
        cls,
        worker: GpuWorker,
        *,
        model_id: str = NEMOTRON_MODEL_ID,
        transcription_delay_ms: int = DEFAULT_DELAY_MS,
        language: str = DEFAULT_LANGUAGE,
        att_context_size: tuple[int, int] | None = None,
    ) -> "NemotronStreamingSTT":
        model = await worker.run_long(PRIORITY_STT, load_nemotron_model, model_id)
        return cls(
            worker,
            model=model,
            model_id=model_id,
            transcription_delay_ms=transcription_delay_ms,
            language=language,
            att_context_size=att_context_size,
        )

    def _ensure_stream(self) -> Any:
        if self._stream is None:
            self._stream = self._stream_factory(
                self._model,
                self._delay_ms,
                self._language,
                self._att_context_size,
            )
        return self._stream

    def _current_partial(self) -> StreamingPartial:
        base_ms = 0 if self._base_ms is None else self._base_ms
        text, timings = group_aligned_tokens(self._tokens, base_ms=base_ms)
        return StreamingPartial(text=text, word_timings=timings)

    def _feed_sync(self, pcm_16k: bytes, session_ms: int) -> StreamingPartial:
        samples = pcm16_to_float32(pcm_16k)
        if self._base_ms is None:
            self._base_ms = max(0, session_ms)
        if samples.size == 0:
            return self._current_partial()
        self._total_samples += int(samples.size)
        rel_ms = (self._total_samples * 1000) // SAMPLE_RATE
        stream = self._ensure_stream()
        emitted = stream.feed(samples, rel_ms=rel_ms)
        if emitted:
            self._tokens.extend(emitted)
        return self._current_partial()

    def _finalize_sync(self) -> StreamingPartial:
        if self._stream is None:
            return self._current_partial()
        rel_ms = (self._total_samples * 1000) // SAMPLE_RATE
        emitted = self._stream.finalize(rel_ms=rel_ms)
        if emitted:
            self._tokens.extend(emitted)
        return self._current_partial()

    def _reset_sync(self) -> None:
        self._stream = None
        self._base_ms = None
        self._total_samples = 0
        self._tokens.clear()

    async def feed(self, pcm_16k: bytes, session_ms: int) -> StreamingPartial:
        return await self._worker.run_with_priority(
            PRIORITY_STT, self._feed_sync, pcm_16k, session_ms
        )

    async def finalize(self) -> StreamingPartial:
        return await self._worker.run_with_priority(PRIORITY_STT, self._finalize_sync)

    async def reset(self) -> None:
        await self._worker.run_with_priority(PRIORITY_STT, self._reset_sync)

import asyncio
import math
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import numpy as np

from voice_agent.config.chat import DEFAULT_CHAT_ANSWER_TOKENS, DEFAULT_CHAT_THINKING_TOKENS
from voice_agent.gpu_worker import PRIORITY_NORMAL, PRIORITY_PREFILL, PRIORITY_STT, GpuWorker
from voice_agent.models.protocols import ChatDelta, StreamingPartial, WordTiming
from voice_agent.scoring.fake_reply import scripted_fake_scoring_reply
from voice_agent.topics.prompts import scripted_fake_topic

VAD_WINDOW_SAMPLES = 512
VAD_WINDOW_BYTES = VAD_WINDOW_SAMPLES * 2
INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
TTS_CHUNK_MS = 40
TTS_CHUNK_SAMPLES = (OUTPUT_SAMPLE_RATE * TTS_CHUNK_MS) // 1000
TTS_CHUNK_BYTES = TTS_CHUNK_SAMPLES * 2

DEFAULT_FINAL_SENTENCE = (
    "I would start with stateless API servers and a Redis cache in front of PostgreSQL."
)

DEFAULT_LLM_REPLIES: tuple[str, ...] = (
    (
        "Today we are designing a distributed rate limiter for high-traffic APIs. "
        "How would you like to start framing the core entities and API calls?"
    ),
    (
        "Good start on the architecture. "
        "How would you handle cache invalidation when writes spike? "
        "What happens if Redis goes down?"
    ),
    (
        "That makes sense for read heavy traffic. "
        "Walk me through your capacity estimate for peak requests per second. "
        "Where do you expect the first bottleneck?"
    ),
    (
        "Interesting tradeoff between consistency and latency. "
        "How would you partition the database once a single primary saturates? "
        "What failure mode worries you most?"
    ),
)

CLAUSE_FREQUENCIES_HZ: tuple[float, ...] = (330.0, 392.0, 440.0, 493.88)


def _tokenize(text: str) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [words[0], *(f" {word}" for word in words[1:])]


def _synthesize_tone_burst(
    *,
    duration_ms: int,
    frequency_hz: float,
    amplitude: float,
    sample_rate: int = OUTPUT_SAMPLE_RATE,
    gap_ms: int = 80,
    fade_ms: int = 20,
) -> bytes:
    total_samples = max(TTS_CHUNK_SAMPLES, (sample_rate * duration_ms) // 1000)
    rem = total_samples % TTS_CHUNK_SAMPLES
    if rem:
        total_samples += TTS_CHUNK_SAMPLES - rem
    gap_samples = min((sample_rate * gap_ms) // 1000, total_samples // 4)
    tone_samples = max(1, total_samples - gap_samples)

    t = np.arange(tone_samples, dtype=np.float64) / float(sample_rate)
    wave = np.sin(2.0 * math.pi * frequency_hz * t) * amplitude

    fade_samples = min((sample_rate * fade_ms) // 1000, tone_samples // 2)
    if fade_samples > 0:
        ramp = 0.5 * (
            1.0 - np.cos(math.pi * np.arange(fade_samples, dtype=np.float64) / fade_samples)
        )
        wave[:fade_samples] *= ramp
        wave[-fade_samples:] *= ramp[::-1]

    out = np.zeros(total_samples, dtype="<i2")
    out[:tone_samples] = np.clip(np.rint(wave), -32768, 32767).astype("<i2")
    return out.tobytes()


def _extract_quote(messages: Sequence[Mapping[str, str]]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            for line in msg.get("content", "").splitlines():
                stripped = line.strip()
                if stripped.startswith("[turn "):
                    return stripped[:120]
    for msg in reversed(messages):
        if msg.get("role") == "user":
            text = msg.get("content", "").strip()
            if text:
                return text[:120]
    return "no transcript lines"


class EnergyVAD:
    def __init__(
        self,
        *,
        rms_threshold: float = 0.015,
        hangover_windows: int = 2,
    ) -> None:
        self._rms_threshold = rms_threshold
        self._hangover_windows = max(0, hangover_windows)
        self._hangover_left = 0

    def speech_probability(self, pcm_16k: bytes) -> float:
        if len(pcm_16k) != VAD_WINDOW_BYTES:
            raise ValueError(
                f"VAD requires {VAD_WINDOW_SAMPLES}-sample ({VAD_WINDOW_BYTES}-byte) windows, "
                f"got {len(pcm_16k)} bytes"
            )
        samples = np.frombuffer(pcm_16k, dtype="<i2").astype(np.float64) / 32768.0
        rms = float(np.sqrt(np.mean(samples * samples)))
        if rms >= self._rms_threshold:
            self._hangover_left = self._hangover_windows
            return 0.9
        if self._hangover_left > 0:
            self._hangover_left -= 1
            return 0.6
        return 0.05

    def reset(self) -> None:
        self._hangover_left = 0


class DevFakeStreamingSTT:
    def __init__(self, worker: GpuWorker) -> None:
        self._worker = worker
        self._total_bytes = 0
        self._timings: list[WordTiming] = []

    def _partial_sync(self) -> StreamingPartial:
        secs = self._total_bytes / float(INPUT_SAMPLE_RATE * 2)
        return StreamingPartial(text=f"(speech {secs:.1f} s)", word_timings=tuple(self._timings))

    def _feed_sync(self, pcm_16k: bytes, session_ms: int) -> StreamingPartial:
        self._total_bytes += len(pcm_16k)
        dur_ms = max(1, (len(pcm_16k) * 1000) // (INPUT_SAMPLE_RATE * 2))
        start_ms = max(session_ms, self._timings[-1].e_ms if self._timings else 0)
        if not self._timings or start_ms - self._timings[-1].s_ms >= 300:
            self._timings.append(
                WordTiming(w=f"w{len(self._timings) + 1}", s_ms=start_ms, e_ms=start_ms + dur_ms)
            )
        return self._partial_sync()

    def _reset_sync(self) -> None:
        self._total_bytes = 0
        self._timings.clear()

    async def feed(self, pcm_16k: bytes, session_ms: int) -> StreamingPartial:
        return await self._worker.run_with_priority(
            PRIORITY_STT, self._feed_sync, pcm_16k, session_ms
        )

    async def finalize(self) -> StreamingPartial:
        return await self._worker.run_with_priority(PRIORITY_STT, self._partial_sync)

    async def reset(self) -> None:
        await self._worker.run_with_priority(PRIORITY_STT, self._reset_sync)


class DevFakeFinalSTT:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        sentence: str = DEFAULT_FINAL_SENTENCE,
    ) -> None:
        self._worker = worker
        self._sentence = sentence

    def _transcribe_sync(self, pcm_16k: bytes, hotwords: tuple[str, ...]) -> str:
        del pcm_16k, hotwords
        return self._sentence

    async def transcribe(self, pcm_16k: bytes, hotwords: tuple[str, ...] = ()) -> str:
        return await self._worker.run_with_priority(
            PRIORITY_STT, self._transcribe_sync, pcm_16k, hotwords
        )


class DevFakeLLM:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        replies: Sequence[str] = DEFAULT_LLM_REPLIES,
        first_token_delay_s: float = 0.0,
        token_delay_s: float = 0.0,
    ) -> None:
        self._worker = worker
        self._replies = tuple(replies) or DEFAULT_LLM_REPLIES
        self._first_token_delay_s = max(0.0, first_token_delay_s)
        self._token_delay_s = max(0.0, token_delay_s)
        self._index = 0
        self._topic_index = 0
        self._kv_state: list[str] = []

    def render(self, messages: Sequence[Mapping[str, str]]) -> str:
        return "".join(f"{m['role']}: {m['content']}\n" for m in messages)

    async def warm_up(self, *, depth_tokens: int = 16000) -> None:
        del depth_tokens

    def _next_reply_tokens_sync(self) -> list[str]:
        reply = self._replies[self._index % len(self._replies)]
        self._index += 1
        return _tokenize(reply)

    async def _wait_delay(self, delay_s: float, cancel_event: asyncio.Event) -> bool:
        if delay_s <= 0.0:
            return cancel_event.is_set()
        try:
            await asyncio.wait_for(cancel_event.wait(), timeout=delay_s)
            return True
        except TimeoutError:
            return cancel_event.is_set()

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[str]:
        del messages
        tokens = await self._worker.run(self._next_reply_tokens_sync)
        for idx, token in enumerate(tokens[:max_tokens]):
            delay = self._first_token_delay_s if idx == 0 else self._token_delay_s
            if await self._wait_delay(delay, cancel_event):
                return
            self._kv_state.append(token)
            yield token

    async def chat_stream(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        thinking: bool = True,
        max_thinking_tokens: int = DEFAULT_CHAT_THINKING_TOKENS,
        max_tokens: int = DEFAULT_CHAT_ANSWER_TOKENS,
        temperature: float | None = None,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[ChatDelta]:
        del temperature
        if max_tokens <= 0 or cancel_event.is_set():
            return
        if not thinking:
            scripted = scripted_fake_topic(messages, self._topic_index)
            if scripted is not None:
                self._topic_index += 1
                for idx, token in enumerate(_tokenize(scripted)[:max_tokens]):
                    delay = self._first_token_delay_s if idx == 0 else self._token_delay_s
                    if await self._wait_delay(delay, cancel_event):
                        return
                    emitted = await self._worker.run(lambda t=token: t)
                    if cancel_event.is_set():
                        return
                    yield ChatDelta("answer", emitted)
                return
        quote = _extract_quote(messages)
        first = True
        if thinking and max_thinking_tokens > 0:
            think_text = "Reviewing the recorded transcript and notes to cite specific turns."
            for token in _tokenize(think_text)[:max_thinking_tokens]:
                delay = self._first_token_delay_s if first else self._token_delay_s
                first = False
                if await self._wait_delay(delay, cancel_event):
                    return
                emitted = await self._worker.run(lambda t=token: t)
                if cancel_event.is_set():
                    return
                yield ChatDelta("thinking", emitted)
        scripted_score = scripted_fake_scoring_reply(messages)
        answer_text = (
            scripted_score
            if scripted_score is not None
            else (
                f"Looking at the session transcript ({quote}), "
                "your answer was concise but could include concrete numbers."
            )
        )
        for token in _tokenize(answer_text)[:max_tokens]:
            delay = self._first_token_delay_s if first else self._token_delay_s
            first = False
            if await self._wait_delay(delay, cancel_event):
                return
            emitted = await self._worker.run(lambda t=token: t)
            if cancel_event.is_set():
                return
            yield ChatDelta("answer", emitted)

    def _checkpoint_sync(self) -> tuple[str, ...]:
        return tuple(self._kv_state)

    def _restore_sync(self, checkpoint: Any) -> None:
        self._kv_state = list(checkpoint)

    def _prefill_sync(self, text: str) -> None:
        self._kv_state.append(text)

    def _reset_sync(self) -> None:
        self._kv_state.clear()
        self._index = 0

    async def checkpoint(self) -> Any:
        return await self._worker.run(self._checkpoint_sync)

    async def restore(self, checkpoint: Any) -> None:
        await self._worker.run(self._restore_sync, checkpoint)

    async def prefill(
        self,
        text: str,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            return
        await self._worker.run_with_priority(PRIORITY_PREFILL, self._prefill_sync, text)

    async def reset(self) -> None:
        await self._worker.run(self._reset_sync)


class DevFakeTTS:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        ms_per_word: int = 140,
        min_clause_ms: int = 400,
        max_clause_ms: int = 1000,
        amplitude: float = 2400.0,
    ) -> None:
        self._worker = worker
        self._ms_per_word = ms_per_word
        self._min_clause_ms = min_clause_ms
        self._max_clause_ms = max_clause_ms
        self._amplitude = amplitude
        self._clause_index = 0

    def _synth_clause_sync(self, text: str) -> bytes:
        words = max(1, len(text.split()))
        duration_ms = max(self._min_clause_ms, min(self._max_clause_ms, words * self._ms_per_word))
        freq = CLAUSE_FREQUENCIES_HZ[self._clause_index % len(CLAUSE_FREQUENCIES_HZ)]
        self._clause_index += 1
        return _synthesize_tone_burst(
            duration_ms=duration_ms,
            frequency_hz=freq,
            amplitude=self._amplitude,
        )

    async def synthesize(
        self,
        text: str,
        *,
        cancel_event: asyncio.Event,
        voice: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[bytes]:
        del voice, speed
        if cancel_event.is_set() or not text.strip():
            return
        pcm = await self._worker.run_with_priority(PRIORITY_NORMAL, self._synth_clause_sync, text)
        for offset in range(0, len(pcm), TTS_CHUNK_BYTES):
            if cancel_event.is_set():
                return
            yield pcm[offset : offset + TTS_CHUNK_BYTES]

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Collection, Mapping, Sequence
from typing import Any

from voice_agent.config.chat import DEFAULT_CHAT_ANSWER_TOKENS, DEFAULT_CHAT_THINKING_TOKENS
from voice_agent.gpu_worker import PRIORITY_PREFILL, PRIORITY_STT, GpuWorker
from voice_agent.models.protocols import ChatDelta, StreamingPartial, WordTiming

VAD_WINDOW_SAMPLES = 512
VAD_WINDOW_BYTES = VAD_WINDOW_SAMPLES * 2


def _sleep_cancellable(delay_s: float, cancel_event: asyncio.Event | None = None) -> bool:
    if delay_s <= 0:
        return cancel_event is not None and cancel_event.is_set()
    deadline = time.monotonic() + delay_s
    while True:
        if cancel_event is not None and cancel_event.is_set():
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.005, remaining))


def _tokenize_response(text: str) -> list[str]:
    words = text.split()
    if not words:
        return []
    return [words[0], *(f" {w}" for w in words[1:])]


def _quote_from_messages(messages: Sequence[Mapping[str, str]]) -> str:
    for msg in messages:
        if msg.get("role") == "user":
            for line in msg.get("content", "").splitlines():
                if line.strip().startswith("[turn "):
                    return line.strip()[:120]
    for msg in reversed(messages):
        if msg.get("role") == "user" and msg.get("content", "").strip():
            return msg.get("content", "").strip()[:120]
    return "session transcript"


class FakeVAD:
    def __init__(
        self,
        probabilities: Sequence[float] = (),
        *,
        default_prob: float = 0.0,
    ) -> None:
        self._probabilities = list(probabilities)
        self._index = 0
        self._default_prob = default_prob
        self.reset_count = 0

    def speech_probability(self, pcm_16k: bytes) -> float:
        if len(pcm_16k) != VAD_WINDOW_BYTES:
            raise ValueError(
                f"VAD requires {VAD_WINDOW_SAMPLES}-sample ({VAD_WINDOW_BYTES}-byte) windows, "
                f"got {len(pcm_16k)} bytes"
            )
        if self._index < len(self._probabilities):
            prob = self._probabilities[self._index]
            self._index += 1
            return prob
        return self._default_prob

    def reset(self) -> None:
        self.reset_count += 1


class FakeStreamingSTT:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        words: Sequence[str] = ("hello", "world"),
        delay_s: float = 0.0,
        fail_with: Exception | None = None,
    ) -> None:
        self._worker = worker
        self._scripted = list(words)
        self._delay_s = delay_s
        self.fail_with = fail_with
        self._timings: list[WordTiming] = []
        self._cursor = 0

    def _feed_sync(self, pcm_16k: bytes, session_ms: int) -> StreamingPartial:
        _sleep_cancellable(self._delay_s)
        if self.fail_with is not None:
            raise self.fail_with
        if self._cursor < len(self._scripted):
            word = self._scripted[self._cursor]
            self._cursor += 1
            duration_ms = max(1, (len(pcm_16k) * 1000) // (16000 * 2))
            start_ms = max(session_ms, self._timings[-1].e_ms if self._timings else 0)
            self._timings.append(WordTiming(w=word, s_ms=start_ms, e_ms=start_ms + duration_ms))
        text = " ".join(item.w for item in self._timings)
        return StreamingPartial(text=text, word_timings=tuple(self._timings))

    def _finalize_sync(self) -> StreamingPartial:
        _sleep_cancellable(self._delay_s)
        if self.fail_with is not None:
            raise self.fail_with
        text = " ".join(item.w for item in self._timings)
        return StreamingPartial(text=text, word_timings=tuple(self._timings))

    def _reset_sync(self) -> None:
        self._timings.clear()
        self._cursor = 0

    async def feed(self, pcm_16k: bytes, session_ms: int) -> StreamingPartial:
        return await self._worker.run_with_priority(
            PRIORITY_STT, self._feed_sync, pcm_16k, session_ms
        )

    async def finalize(self) -> StreamingPartial:
        return await self._worker.run_with_priority(PRIORITY_STT, self._finalize_sync)

    async def reset(self) -> None:
        await self._worker.run_with_priority(PRIORITY_STT, self._reset_sync)


class FakeFinalSTT:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        transcripts: Sequence[str] = ("hello world",),
        delay_s: float = 0.0,
        fail_with: Exception | None = None,
    ) -> None:
        self._worker = worker
        self._transcripts = list(transcripts)
        self._index = 0
        self._delay_s = delay_s
        self.fail_with = fail_with
        self.calls: list[tuple[bytes, tuple[str, ...]]] = []

    def _transcribe_sync(self, pcm_16k: bytes, hotwords: tuple[str, ...]) -> str:
        _sleep_cancellable(self._delay_s)
        if self.fail_with is not None:
            raise self.fail_with
        self.calls.append((pcm_16k, hotwords))
        if not self._transcripts:
            return ""
        idx = min(self._index, len(self._transcripts) - 1)
        self._index += 1
        return self._transcripts[idx]

    async def transcribe(self, pcm_16k: bytes, hotwords: tuple[str, ...] = ()) -> str:
        return await self._worker.run_with_priority(
            PRIORITY_STT, self._transcribe_sync, pcm_16k, hotwords
        )


class FakeLLM:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        responses: Sequence[str] = ("Sounds good. Tell me about scaling.",),
        first_token_delay_s: float = 0.0,
        token_delay_s: float = 0.0,
        prefill_delay_s: float = 0.0,
        fail_with: Exception | None = None,
        renderer: Callable[[Sequence[Mapping[str, str]]], str] | None = None,
        simulate_stream_prefill: bool = False,
        chat_thinking: str = "Checking the transcript and notes before answering.",
        chat_answer: str | Callable[[Sequence[Mapping[str, str]]], str] | None = None,
    ) -> None:
        self._worker, self._responses, self._response_index = worker, list(responses), 0
        self.first_token_delay_s, self.token_delay_s = first_token_delay_s, token_delay_s
        self.prefill_delay_s, self.fail_with = prefill_delay_s, fail_with
        self._renderer, self._simulate_stream_prefill = renderer, simulate_stream_prefill
        self.chat_thinking, self.chat_answer = chat_thinking, chat_answer
        self.kv_state: list[str] = []
        self.calls: list[list[dict[str, str]]] = []
        self.chat_calls: list[dict[str, Any]] = []
        self.ops: list[tuple[str, Any]] = []

    def render(self, messages: Sequence[Mapping[str, str]]) -> str:
        if self._renderer is not None:
            return self._renderer(messages)
        return "".join(f"{m['role']}: {m['content']}\n" for m in messages)

    def _next_tokens_sync(self, messages: list[dict[str, str]]) -> list[str]:
        self.calls.append([dict(m) for m in messages])
        self.ops.append(("stream_start", len(messages)))
        if self._simulate_stream_prefill:
            rendered = self.render(messages)
            current = "".join(self.kv_state)
            if rendered.startswith(current):
                suffix = rendered[len(current) :]
                if suffix:
                    self.kv_state.append(suffix)
                    self.ops.append(("stream_prefill", suffix))
            else:
                self.kv_state = [rendered]
                self.ops.append(("stream_reset_prefill", rendered))
        if not self._responses:
            return []
        idx = min(self._response_index, len(self._responses) - 1)
        self._response_index += 1
        return _tokenize_response(self._responses[idx])

    def _emit_token_sync(
        self,
        token: str,
        delay_s: float,
        cancel_event: asyncio.Event,
    ) -> str | None:
        if _sleep_cancellable(delay_s, cancel_event):
            return None
        if self.fail_with is not None:
            raise self.fail_with
        if cancel_event.is_set():
            return None
        self.kv_state.append(token)
        return token

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[str]:
        tokens = await self._worker.run(self._next_tokens_sync, messages)
        for idx, token in enumerate(tokens[:max_tokens]):
            if cancel_event.is_set():
                self.ops.append(("stream_cancelled", idx))
                return
            delay_s = self.first_token_delay_s if idx == 0 else self.token_delay_s
            emitted = await self._worker.run(self._emit_token_sync, token, delay_s, cancel_event)
            if emitted is None:
                self.ops.append(("stream_cancelled", idx))
                return
            yield emitted

    def _emit_chat_token_sync(
        self,
        token: str,
        delay_s: float,
        cancel_event: asyncio.Event,
    ) -> str | None:
        if _sleep_cancellable(delay_s, cancel_event):
            return None
        if self.fail_with is not None:
            raise self.fail_with
        if cancel_event.is_set():
            return None
        return token

    def _resolve_chat_answer(self, messages: Sequence[Mapping[str, str]]) -> str:
        if callable(self.chat_answer):
            return self.chat_answer(messages)
        if self.chat_answer is not None:
            return self.chat_answer
        return f"From the session: {_quote_from_messages(messages)}"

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
        if max_tokens <= 0 or cancel_event.is_set():
            return
        self.chat_calls.append(
            {
                "messages": [dict(m) for m in messages],
                "thinking": thinking,
                "max_thinking_tokens": max_thinking_tokens,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        segments: list[tuple[str, str]] = []
        if thinking and max_thinking_tokens > 0 and self.chat_thinking:
            think_toks = _tokenize_response(self.chat_thinking)[:max_thinking_tokens]
            segments.extend(("thinking", tok) for tok in think_toks)
        ans_toks = _tokenize_response(self._resolve_chat_answer(messages))[:max_tokens]
        segments.extend(("answer", tok) for tok in ans_toks)
        for idx, (kind, token) in enumerate(segments):
            if cancel_event.is_set():
                return
            delay_s = self.first_token_delay_s if idx == 0 else self.token_delay_s
            emitted = await self._worker.run(
                self._emit_chat_token_sync, token, delay_s, cancel_event
            )
            if emitted is None:
                return
            yield ChatDelta("thinking" if kind == "thinking" else "answer", emitted)

    def _checkpoint_sync(self) -> tuple[str, ...]:
        snap = tuple(self.kv_state)
        self.ops.append(("checkpoint", snap))
        return snap

    def _restore_sync(self, checkpoint: Any) -> None:
        self.kv_state = list(checkpoint)
        self.ops.append(("restore", tuple(self.kv_state)))

    def _prefill_sync(self, text: str, cancel_event: asyncio.Event | None) -> None:
        if _sleep_cancellable(self.prefill_delay_s, cancel_event):
            return
        if self.fail_with is not None:
            raise self.fail_with
        if cancel_event is not None and cancel_event.is_set():
            return
        self.kv_state.append(text)
        self.ops.append(("prefill", text))

    async def checkpoint(self) -> Any:
        return await self._worker.run(self._checkpoint_sync)

    async def restore(self, checkpoint: Any) -> None:
        await self._worker.run(self._restore_sync, checkpoint)

    def _reset_sync(self) -> None:
        self.kv_state.clear()
        self.ops.append(("reset", None))

    async def prefill(
        self,
        text: str,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        await self._worker.run_with_priority(
            PRIORITY_PREFILL, self._prefill_sync, text, cancel_event
        )

    async def reset(self) -> None:
        await self._worker.run(self._reset_sync)


class FakeTTS:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        sample_rate: int = 24000,
        chunk_ms: int = 20,
        chunks_per_word: int = 2,
        chunk_delay_s: float = 0.0,
        fail_with: Exception | None = None,
        available_voices: Collection[str] | None = None,
    ) -> None:
        self._worker = worker
        self.sample_rate, self.chunk_ms = sample_rate, chunk_ms
        self.chunks_per_word, self.chunk_delay_s = chunks_per_word, chunk_delay_s
        self.fail_with = fail_with
        self._available_voices = (
            frozenset(available_voices) if available_voices is not None else None
        )
        self.calls: list[str] = []
        self.voice_calls: list[tuple[str, str | None, float | None]] = []

    def has_voice(self, voice: str) -> bool:
        return self._available_voices is None or voice in self._available_voices

    def _chunk_bytes(self) -> int:
        return (self.sample_rate * 2 * self.chunk_ms) // 1000

    def _synth_chunk_sync(self, cancel_event: asyncio.Event) -> bytes | None:
        if _sleep_cancellable(self.chunk_delay_s, cancel_event):
            return None
        if self.fail_with is not None:
            raise self.fail_with
        return None if cancel_event.is_set() else b"\x00" * self._chunk_bytes()

    async def synthesize(
        self,
        text: str,
        *,
        cancel_event: asyncio.Event,
        voice: str | None = None,
        speed: float | None = None,
    ) -> AsyncIterator[bytes]:
        if cancel_event.is_set():
            return
        self.calls.append(text)
        self.voice_calls.append((text, voice, speed))
        count = max(1, len(text.split()) * self.chunks_per_word)
        for _ in range(count):
            if cancel_event.is_set():
                return
            chunk = await self._worker.run(self._synth_chunk_sync, cancel_event)
            if chunk is None:
                return
            yield chunk

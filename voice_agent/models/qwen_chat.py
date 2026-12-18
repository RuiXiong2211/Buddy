import asyncio
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from voice_agent.config.chat import (
    CHAT_DECODE_BATCH_SIZE,
    DEFAULT_CHAT_ANSWER_TOKENS,
    DEFAULT_CHAT_THINKING_TOKENS,
)
from voice_agent.gpu_worker import PRIORITY_NORMAL, GpuWorker
from voice_agent.models.protocols import ChatDelta
from voice_agent.models.qwen_cache import (
    QWEN_CLOSE_THINK_TEXT,
    QWEN_GENERATION_PROMPT_OFF,
    QWEN_GENERATION_PROMPT_ON,
    clear_mlx_cache,
    eval_cache,
    render_qwen_messages,
    resolve_think_end_ids,
    synchronize_gpu,
)


@dataclass(slots=True)
class _ChatState:
    cache: list[Any]
    gen: Iterator[tuple[Any, Any]] | None
    detokenizer: Any | None
    phase: Literal["thinking", "answer"]
    thinking_tokens: int
    answer_tokens: int
    max_thinking_tokens: int
    max_tokens: int
    temperature: float | None = None
    answer_started: bool = False
    done: bool = False


def _flush_detok(detok: Any | None) -> str:
    if detok is None:
        return ""
    detok.finalize()
    return str(detok.last_segment)


def _reset_detok(detok: Any | None) -> None:
    if detok is not None:
        detok.reset()


def _close_gen(gen: Iterator[tuple[Any, Any]] | None) -> None:
    if gen is None:
        return
    close = getattr(gen, "close", None)
    if callable(close):
        close()


def _decode_token(tokenizer: Any, detok: Any | None, token_id: int) -> str:
    if detok is not None:
        detok.add_token(token_id)
        return str(detok.last_segment)
    return str(tokenizer.decode([token_id]))


def _clean_answer_start(state: _ChatState, text: str) -> str:
    if state.answer_started or not text:
        return text
    stripped = text.lstrip("\r\n")
    if stripped:
        state.answer_started = True
    return stripped


class QwenChatRunner:
    def __init__(
        self,
        *,
        worker: GpuWorker,
        model: Any,
        tokenizer: Any,
        stop_ids: frozenset[int],
        prefill_step_size: int,
        cache_factory: Callable[[Any], list[Any]],
        get_step_fn: Callable[[], Callable[..., Iterator[tuple[Any, Any]]]],
        get_sampler: Callable[..., Any],
        array_fn: Callable[[Sequence[int]], Any],
        encode_fn: Callable[[str], list[int]],
        batch_size: int = CHAT_DECODE_BATCH_SIZE,
    ) -> None:
        self._worker = worker
        self._model = model
        self._tokenizer = tokenizer
        self._stop_ids = stop_ids
        self._think_end_ids = resolve_think_end_ids(tokenizer)
        self._prefill_step_size = prefill_step_size
        self._cache_factory = cache_factory
        self._get_step_fn = get_step_fn
        self._get_sampler = get_sampler
        self._array_fn = array_fn
        self._encode = encode_fn
        self._batch_size = max(1, batch_size)

    @classmethod
    def from_llm(cls, llm: Any) -> "QwenChatRunner":
        return cls(
            worker=llm._worker,
            model=llm._model,
            tokenizer=llm._tokenizer,
            stop_ids=llm._stop_ids,
            prefill_step_size=llm._prefill_step_size,
            cache_factory=llm._cache_factory,
            get_step_fn=llm._get_step_fn,
            get_sampler=llm._get_sampler,
            array_fn=llm._array_fn,
            encode_fn=llm._encode,
        )

    def _prefill_chunk_sync(
        self,
        cache: list[Any],
        chunk_ids: Sequence[int],
        cancel_event: asyncio.Event,
    ) -> bool:
        if cancel_event.is_set():
            return False
        arr = self._array_fn(chunk_ids)
        batch = arr[None] if hasattr(arr, "shape") else [list(chunk_ids)]
        self._model(batch, cache=cache)
        eval_cache(cache)
        return True

    def _open_gen(
        self,
        ids: Sequence[int],
        cache: list[Any],
        max_tokens: int,
        temperature: float | None = None,
    ) -> Iterator[tuple[Any, Any]]:
        sampler = self._get_sampler() if temperature is None else self._get_sampler(temperature)
        return self._get_step_fn()(
            self._array_fn(ids),
            self._model,
            max_tokens=max_tokens,
            sampler=sampler,
            prompt_cache=cache,
            prefill_step_size=self._prefill_step_size,
        )

    def _init_state_sync(
        self,
        cache: list[Any],
        tail_ids: Sequence[int],
        *,
        thinking: bool,
        max_thinking_tokens: int,
        max_tokens: int,
        temperature: float | None = None,
    ) -> _ChatState:
        detok = getattr(self._tokenizer, "detokenizer", None)
        _reset_detok(detok)
        if not thinking:
            gen = self._open_gen(tail_ids, cache, max_tokens, temperature)
            return _ChatState(
                cache=cache,
                gen=gen,
                detokenizer=detok,
                phase="answer",
                thinking_tokens=0,
                answer_tokens=0,
                max_thinking_tokens=0,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        if max_thinking_tokens <= 0:
            close_ids = self._encode(QWEN_CLOSE_THINK_TEXT)
            gen = self._open_gen([*tail_ids, *close_ids], cache, max_tokens, temperature)
            return _ChatState(
                cache=cache,
                gen=gen,
                detokenizer=detok,
                phase="answer",
                thinking_tokens=0,
                answer_tokens=0,
                max_thinking_tokens=0,
                max_tokens=max_tokens,
                temperature=temperature,
            )
        gen = self._open_gen(tail_ids, cache, max_thinking_tokens + max_tokens, temperature)
        return _ChatState(
            cache=cache,
            gen=gen,
            detokenizer=detok,
            phase="thinking",
            thinking_tokens=0,
            answer_tokens=0,
            max_thinking_tokens=max_thinking_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    def _force_close_think_sync(self, state: _ChatState) -> list[ChatDelta]:
        deltas: list[ChatDelta] = []
        flushed = _flush_detok(state.detokenizer)
        if flushed:
            deltas.append(ChatDelta("thinking", flushed))
        _close_gen(state.gen)
        state.gen = None
        _reset_detok(state.detokenizer)
        state.phase = "answer"
        close_ids = self._encode(QWEN_CLOSE_THINK_TEXT)
        if not close_ids or state.max_tokens <= 0:
            state.done = True
            return deltas
        state.gen = self._open_gen(close_ids, state.cache, state.max_tokens, state.temperature)
        return deltas

    def _step_batch_sync(
        self, state: _ChatState, cancel_event: asyncio.Event
    ) -> tuple[list[ChatDelta], bool]:
        deltas: list[ChatDelta] = []
        for _ in range(self._batch_size):
            if cancel_event.is_set() or state.done or state.gen is None:
                return deltas, True
            try:
                token_val, _ = next(state.gen)
            except StopIteration:
                flushed = _flush_detok(state.detokenizer)
                if flushed:
                    text = (
                        _clean_answer_start(state, flushed) if state.phase == "answer" else flushed
                    )
                    if text:
                        deltas.append(ChatDelta(state.phase, text))
                state.done = True
                return deltas, True
            token_id = int(token_val)
            if token_id in self._stop_ids:
                flushed = _flush_detok(state.detokenizer)
                if flushed:
                    text = (
                        _clean_answer_start(state, flushed) if state.phase == "answer" else flushed
                    )
                    if text:
                        deltas.append(ChatDelta(state.phase, text))
                state.done = True
                return deltas, True
            if state.phase == "thinking":
                if token_id in self._think_end_ids:
                    flushed = _flush_detok(state.detokenizer)
                    if flushed:
                        deltas.append(ChatDelta("thinking", flushed))
                    _reset_detok(state.detokenizer)
                    state.phase = "answer"
                    continue
                seg = _decode_token(self._tokenizer, state.detokenizer, token_id)
                state.thinking_tokens += 1
                if seg:
                    deltas.append(ChatDelta("thinking", seg))
                if state.thinking_tokens >= state.max_thinking_tokens:
                    deltas.extend(self._force_close_think_sync(state))
                    return deltas, state.done
                continue
            seg = _decode_token(self._tokenizer, state.detokenizer, token_id)
            state.answer_tokens += 1
            cleaned = _clean_answer_start(state, seg)
            if cleaned:
                deltas.append(ChatDelta("answer", cleaned))
            if state.answer_tokens >= state.max_tokens:
                flushed = _flush_detok(state.detokenizer)
                cleaned_flush = _clean_answer_start(state, flushed)
                if cleaned_flush:
                    deltas.append(ChatDelta("answer", cleaned_flush))
                state.done = True
                return deltas, True
        return deltas, state.done

    def _cleanup_sync(self, state: _ChatState | None, cache: list[Any] | None) -> None:
        if state is not None:
            _close_gen(state.gen)
            state.gen = None
            state.cache = []
        del cache
        synchronize_gpu()
        clear_mlx_cache()

    async def stream(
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
        gen_prompt = QWEN_GENERATION_PROMPT_ON if thinking else QWEN_GENERATION_PROMPT_OFF
        full_prompt = render_qwen_messages(messages) + gen_prompt
        ids = await self._worker.run_with_priority(PRIORITY_NORMAL, self._encode, full_prompt)
        if not ids or cancel_event.is_set():
            return
        cache: list[Any] | None = await self._worker.run_with_priority(
            PRIORITY_NORMAL, self._cache_factory, self._model
        )
        state: _ChatState | None = None
        try:
            step = self._prefill_step_size
            if len(ids) > step:
                split = ((len(ids) - 1) // step) * step
                for start in range(0, split, step):
                    if cancel_event.is_set():
                        return
                    ok = await self._worker.run_long(
                        PRIORITY_NORMAL,
                        self._prefill_chunk_sync,
                        cache,
                        ids[start : start + step],
                        cancel_event,
                    )
                    if not ok or cancel_event.is_set():
                        return
                tail_ids = ids[split:]
            else:
                tail_ids = ids
            if cancel_event.is_set():
                return
            state = await self._worker.run_long(
                PRIORITY_NORMAL,
                self._init_state_sync,
                cache,
                tail_ids,
                thinking=thinking,
                max_thinking_tokens=max_thinking_tokens,
                max_tokens=max_tokens,
                temperature=temperature,
            )
            while not cancel_event.is_set():
                deltas, done = await self._worker.run_long(
                    PRIORITY_NORMAL, self._step_batch_sync, state, cancel_event
                )
                for delta in deltas:
                    if cancel_event.is_set():
                        return
                    yield delta
                if done:
                    return
        finally:
            if not self._worker.is_closed:
                await self._worker.run_with_priority(
                    PRIORITY_NORMAL, self._cleanup_sync, state, cache
                )

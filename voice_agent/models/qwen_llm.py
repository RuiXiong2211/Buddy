import asyncio
from collections.abc import AsyncIterator, Callable, Iterator, Mapping, Sequence
from typing import Any

from voice_agent.config.chat import DEFAULT_CHAT_ANSWER_TOKENS, DEFAULT_CHAT_THINKING_TOKENS
from voice_agent.gpu_worker import PRIORITY_NORMAL, PRIORITY_PREFILL, GpuWorker
from voice_agent.models._hf import resolve_local_model_path
from voice_agent.models.protocols import ChatDelta
from voice_agent.models.qwen_cache import (
    QWEN_GENERATION_PROMPT_OFF,
    QWEN_STOP_IDS,
    QwenCheckpoint,
    checkpoint_cache,
    clear_mlx_cache,
    eval_cache,
    render_qwen_message,
    render_qwen_messages,
    resolve_stop_ids,
    restore_cache,
    synchronize_gpu,
)
from voice_agent.models.qwen_chat import QwenChatRunner
from voice_agent.models.qwen_stream import STREAM_END, StreamState, close_stream, step_stream

__all__ = [
    "DEFAULT_PREFILL_STEP",
    "DEFAULT_WARMUP_TOKENS",
    "QWEN_GENERATION_PROMPT_OFF",
    "QWEN_LLM_MODEL_ID",
    "QWEN_STOP_IDS",
    "QwenCheckpoint",
    "QwenLLM",
    "load_qwen_llm",
    "render_qwen_messages",
]

QWEN_LLM_MODEL_ID = "mlx-community/Qwen3.6-35B-A3B-4bit"
DEFAULT_PREFILL_STEP = 512
DEFAULT_WARMUP_TOKENS = 16000


def load_qwen_llm(model_id: str = QWEN_LLM_MODEL_ID) -> tuple[Any, Any]:
    from mlx_lm import load

    path = resolve_local_model_path(model_id)
    loaded = load(str(path))
    return loaded[0], loaded[1]


def _default_cache_factory(model: Any) -> list[Any]:
    from mlx_lm.models.cache import make_prompt_cache

    return make_prompt_cache(model)


def _default_sampler(temperature: float, top_p: float) -> Any:
    from mlx_lm.sample_utils import make_sampler

    return make_sampler(temp=temperature, top_p=top_p)


def _make_array(ids: Sequence[int]) -> Any:
    import mlx.core as mx

    return mx.array(list(ids))


class QwenLLM:
    def __init__(
        self,
        worker: GpuWorker,
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        model_id: str = QWEN_LLM_MODEL_ID,
        prefill_step_size: int = DEFAULT_PREFILL_STEP,
        temperature: float = 0.7,
        top_p: float = 0.95,
        cache_factory: Callable[[Any], list[Any]] | None = None,
        step_fn: Callable[..., Iterator[tuple[Any, Any]]] | None = None,
        sampler: Any | None = None,
        array_fn: Callable[[Sequence[int]], Any] | None = None,
        stall_s: float = 0.0,
    ) -> None:
        self._worker = worker
        if model is None or tokenizer is None:
            model, tokenizer = load_qwen_llm(model_id)
        self._model: Any = model
        self._tokenizer: Any = tokenizer
        self._prefill_step_size = prefill_step_size
        self._temperature = temperature
        self._top_p = top_p
        self._cache_factory = _default_cache_factory if cache_factory is None else cache_factory
        self._step_fn = step_fn
        self._sampler = sampler
        self._array_fn = _make_array if array_fn is None else array_fn
        self._stop_ids = resolve_stop_ids(tokenizer)
        self.stall_s = max(0.0, stall_s)
        self._cache: list[Any] = self._cache_factory(self._model)
        self._kv_text: str | None = ""

    @classmethod
    async def create(
        cls,
        worker: GpuWorker,
        *,
        model_id: str = QWEN_LLM_MODEL_ID,
        prefill_step_size: int = DEFAULT_PREFILL_STEP,
        temperature: float = 0.7,
        top_p: float = 0.95,
        stall_s: float = 0.0,
    ) -> "QwenLLM":
        model, tokenizer = await worker.run_long(PRIORITY_NORMAL, load_qwen_llm, model_id)
        return cls(
            worker,
            model=model,
            tokenizer=tokenizer,
            model_id=model_id,
            prefill_step_size=prefill_step_size,
            temperature=temperature,
            top_p=top_p,
            stall_s=stall_s,
        )

    @property
    def kv_text(self) -> str | None:
        return self._kv_text

    def render(self, messages: Sequence[Mapping[str, str]]) -> str:
        return render_qwen_messages(messages)

    def _encode(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self._tokenizer.encode(text, add_special_tokens=False))

    def _get_step_fn(self) -> Callable[..., Iterator[tuple[Any, Any]]]:
        if self._step_fn is not None:
            return self._step_fn
        from mlx_lm.generate import generate_step

        return generate_step

    def _get_sampler(self, temperature: float | None = None) -> Any:
        if temperature is not None and self._sampler is None:
            return _default_sampler(temperature, self._top_p)
        if self._sampler is None:
            self._sampler = _default_sampler(self._temperature, self._top_p)
        return self._sampler

    def _prefill_chunk_sync(
        self,
        cache: list[Any],
        chunk_ids: Sequence[int],
        cancel_event: asyncio.Event | None,
    ) -> bool:
        if cancel_event is not None and cancel_event.is_set():
            return False
        arr = self._array_fn(chunk_ids)
        batch = arr[None] if hasattr(arr, "shape") else [list(chunk_ids)]
        self._model(batch, cache=cache)
        eval_cache(cache)
        return True

    def _checkpoint_sync(self) -> QwenCheckpoint:
        return checkpoint_cache(self._cache, self._kv_text)

    def _restore_sync(self, checkpoint: QwenCheckpoint) -> None:
        self._kv_text = restore_cache(self._cache, checkpoint)

    def _reset_sync(self) -> None:
        self._cache = self._cache_factory(self._model)
        self._kv_text = ""

    def _start_prefill_sync(self, text: str) -> tuple[str | None, list[int]]:
        prev = self._kv_text
        self._kv_text = None
        return prev, self._encode(text)

    def _finish_prefill_sync(self, prev: str | None, text: str) -> None:
        self._kv_text = ("" if prev is None else prev) + text

    async def checkpoint(self) -> QwenCheckpoint:
        return await self._worker.run(self._checkpoint_sync)

    async def restore(self, checkpoint: Any) -> None:
        await self._worker.run(self._restore_sync, checkpoint)

    async def reset(self) -> None:
        await self._worker.run(self._reset_sync)

    async def prefill(
        self,
        text: str,
        *,
        cancel_event: asyncio.Event | None = None,
    ) -> None:
        if not text or (cancel_event is not None and cancel_event.is_set()):
            return
        prev, ids = await self._worker.run_with_priority(
            PRIORITY_PREFILL, self._start_prefill_sync, text
        )
        if not ids:
            await self._worker.run_with_priority(
                PRIORITY_PREFILL, self._finish_prefill_sync, prev, text
            )
            return
        step = self._prefill_step_size
        for start in range(0, len(ids), step):
            if cancel_event is not None and cancel_event.is_set():
                return
            ok = await self._worker.run_with_priority(
                PRIORITY_PREFILL,
                self._prefill_chunk_sync,
                self._cache,
                ids[start : start + step],
                cancel_event,
            )
            if not ok or (cancel_event is not None and cancel_event.is_set()):
                return
        await self._worker.run_with_priority(
            PRIORITY_PREFILL, self._finish_prefill_sync, prev, text
        )

    def _prepare_stream_ids_sync(self, full_prompt: str) -> list[int]:
        if self._kv_text is not None and full_prompt.startswith(self._kv_text):
            suffix = full_prompt[len(self._kv_text) :]
        else:
            self._cache = self._cache_factory(self._model)
            suffix = full_prompt
        self._kv_text = None
        return self._encode(suffix)

    def _open_stream_sync(self, tail_ids: Sequence[int], max_tokens: int) -> StreamState:
        gen = self._get_step_fn()(
            self._array_fn(tail_ids),
            self._model,
            max_tokens=max_tokens,
            sampler=self._get_sampler(),
            prompt_cache=self._cache,
            prefill_step_size=self._prefill_step_size,
        )
        detok = getattr(self._tokenizer, "detokenizer", None)
        if detok is not None:
            detok.reset()
        return StreamState(gen=gen, detokenizer=detok)

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[str]:
        if max_tokens <= 0 or cancel_event.is_set():
            return
        if self.stall_s > 0.0:
            try:
                await asyncio.wait_for(cancel_event.wait(), timeout=self.stall_s)
                return
            except TimeoutError:
                pass
        if cancel_event.is_set():
            return
        full_prompt = self.render(messages) + QWEN_GENERATION_PROMPT_OFF
        ids = await self._worker.run(self._prepare_stream_ids_sync, full_prompt)
        if not ids or cancel_event.is_set():
            return
        step = self._prefill_step_size
        if len(ids) > step:
            split = ((len(ids) - 1) // step) * step
            for start in range(0, split, step):
                if cancel_event.is_set():
                    return
                ok = await self._worker.run(
                    self._prefill_chunk_sync,
                    self._cache,
                    ids[start : start + step],
                    cancel_event,
                )
                if not ok or cancel_event.is_set():
                    return
            tail_ids = ids[split:]
        else:
            tail_ids = ids
        state = await self._worker.run(self._open_stream_sync, tail_ids, max_tokens)
        try:
            while not cancel_event.is_set():
                marker, segment = await self._worker.run(
                    step_stream, state, cancel_event, self._stop_ids, self._tokenizer
                )
                if marker is STREAM_END:
                    if segment and not cancel_event.is_set():
                        yield segment
                    return
                if segment and not cancel_event.is_set():
                    yield segment
        finally:
            if not self._worker.is_closed:
                await self._worker.run(close_stream, state)

    def _warm_up_sync(self, depth_tokens: int, decode_tokens: int) -> None:
        warm_cache = self._cache_factory(self._model)
        seed = self._encode("Warm up context for system design interview. ") or [1]
        prefix_ids = (seed * (depth_tokens // len(seed) + 1))[:depth_tokens]
        step = self._prefill_step_size
        for start in range(0, len(prefix_ids), step):
            self._prefill_chunk_sync(warm_cache, prefix_ids[start : start + step], None)
        suffix_ids = self._encode(
            render_qwen_message("user", "Ready.") + QWEN_GENERATION_PROMPT_OFF
        ) or [1]
        gen = self._get_step_fn()(
            self._array_fn(suffix_ids),
            self._model,
            max_tokens=decode_tokens,
            sampler=self._get_sampler(),
            prompt_cache=warm_cache,
            prefill_step_size=step,
        )
        try:
            for _ in gen:
                pass
        finally:
            close = getattr(gen, "close", None)
            if callable(close):
                close()
            synchronize_gpu()
            del warm_cache
            clear_mlx_cache()
        self._reset_sync()

    async def warm_up(
        self,
        *,
        depth_tokens: int = DEFAULT_WARMUP_TOKENS,
        decode_tokens: int = 16,
    ) -> None:
        await self._worker.run_long(
            PRIORITY_NORMAL, self._warm_up_sync, depth_tokens, decode_tokens
        )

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
        async for delta in QwenChatRunner.from_llm(self).stream(
            messages,
            thinking=thinking,
            max_thinking_tokens=max_thinking_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            cancel_event=cancel_event,
        ):
            yield delta

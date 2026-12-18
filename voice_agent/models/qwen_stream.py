import asyncio
from collections.abc import Collection, Iterator
from dataclasses import dataclass
from typing import Any

from voice_agent.models.qwen_cache import synchronize_gpu

STREAM_END = object()


@dataclass(slots=True)
class StreamState:
    gen: Iterator[tuple[Any, Any]]
    detokenizer: Any | None
    closed: bool = False


def flush_detokenizer(state: StreamState) -> str:
    if state.detokenizer is None:
        return ""
    state.detokenizer.finalize()
    return str(state.detokenizer.last_segment)


def step_stream(
    state: StreamState, cancel_event: asyncio.Event, stop_ids: Collection[int], tokenizer: Any
) -> tuple[Any, str]:
    if cancel_event.is_set():
        return STREAM_END, ""
    try:
        token_val, _ = next(state.gen)
    except StopIteration:
        return STREAM_END, flush_detokenizer(state)
    token_id = int(token_val)
    if token_id in stop_ids:
        return STREAM_END, flush_detokenizer(state)
    if state.detokenizer is not None:
        state.detokenizer.add_token(token_id)
        return token_id, str(state.detokenizer.last_segment)
    return token_id, str(tokenizer.decode([token_id]))


def close_stream(state: StreamState) -> None:
    if state.closed:
        return
    state.closed = True
    close = getattr(state.gen, "close", None)
    if callable(close):
        close()
    synchronize_gpu()

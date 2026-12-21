import contextlib
import copy
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

QWEN_GENERATION_PROMPT_OFF = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
QWEN_GENERATION_PROMPT_ON = "<|im_start|>assistant\n<think>\n"
QWEN_CLOSE_THINK_TEXT = "\n</think>\n\n"
QWEN_THINK_END_TOKEN_ID = 248069
QWEN_STOP_IDS = frozenset({248046})


@dataclass(slots=True)
class QwenCheckpoint:
    offsets: list[int | None]
    saved: list[Any]
    kv_text: str | None


def render_qwen_message(role: str, content: str) -> str:
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


def render_qwen_messages(messages: Sequence[Mapping[str, str]]) -> str:
    return "".join(render_qwen_message(m["role"], m["content"]) for m in messages)


def is_plain_kv(layer: Any) -> bool:
    return type(layer).__name__ == "KVCache"


def eval_cache(layers: Sequence[Any]) -> None:
    states = [layer.state for layer in layers if layer is not None and hasattr(layer, "state")]
    if not states:
        return
    try:
        import mlx.core as mx

        mx.eval(states)
    except Exception:
        return


def synchronize_gpu() -> None:
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return
    try:
        mx.synchronize()
    except Exception:
        return


def clear_mlx_cache() -> None:
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return
    try:
        mx.clear_cache()
    except Exception:
        return


def read_mlx_memory_bytes() -> tuple[int, int]:
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return 0, 0
    try:
        active = int(mx.get_active_memory())
    except Exception:
        active = 0
    try:
        cache = int(mx.get_cache_memory()) if hasattr(mx, "get_cache_memory") else 0
    except Exception:
        cache = 0
    return active, cache


def checkpoint_cache(cache: Sequence[Any], kv_text: str | None) -> QwenCheckpoint:
    offsets = [layer.offset if is_plain_kv(layer) else None for layer in cache]
    saved = [None if is_plain_kv(layer) else copy.deepcopy(layer) for layer in cache]
    eval_cache([layer for layer in saved if layer is not None])
    return QwenCheckpoint(offsets=offsets, saved=saved, kv_text=kv_text)


def restore_cache(cache: list[Any], checkpoint: QwenCheckpoint) -> str | None:
    if len(checkpoint.offsets) != len(cache):
        raise ValueError("checkpoint layer count does not match cache")
    for idx, layer in enumerate(cache):
        offset = checkpoint.offsets[idx]
        if offset is not None:
            layer.trim(layer.offset - offset)
            continue
        cache[idx] = copy.deepcopy(checkpoint.saved[idx])
    eval_cache(cache)
    return checkpoint.kv_text


def _collect_int_ids(value: Any) -> list[int]:
    if value is None or isinstance(value, bool):
        return []
    if isinstance(value, int):
        return [value]
    if isinstance(value, Iterable) and not isinstance(value, str | bytes):
        return [int(x) for x in value if isinstance(x, int) and not isinstance(x, bool)]
    return []


def resolve_stop_ids(tokenizer: Any) -> frozenset[int]:
    ids: set[int] = set(_collect_int_ids(QWEN_STOP_IDS))
    ids.update(_collect_int_ids(getattr(tokenizer, "eos_token_ids", None)))
    ids.update(_collect_int_ids(getattr(tokenizer, "eos_token_id", None)))
    return frozenset(ids)


def resolve_think_end_ids(tokenizer: Any) -> frozenset[int]:
    ids = {QWEN_THINK_END_TOKEN_ID}
    encode: Any = getattr(tokenizer, "encode", None)
    if callable(encode):
        with contextlib.suppress(Exception):
            raw: Any = encode("</think>", add_special_tokens=False)
            if isinstance(raw, Sequence) and len(raw) == 1 and isinstance(raw[0], int):
                ids.add(raw[0])
    return frozenset(ids)

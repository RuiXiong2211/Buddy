import argparse
import copy
import random
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from bench.llm_common import (
    FORMATS,
    MODELS,
    NOTES_PATH,
    REASONING_CAPS,
    build_prefix,
    cache_bytes,
    encode,
    free_model_memory,
    load_llm,
    new_cache,
    prefill,
    run_turn,
    save_partial,
    summarize,
    user_suffix,
)
from voice_agent.ops.stamp import write_result

QUESTION = "What are the three most important considerations when sharding a database?"
HEARD = "Sharding mostly comes down to picking a good shard key, planning for rebalancing, and"


@dataclass
class Checkpoint:
    offsets: list[int | None]
    saved: list[Any]


def is_plain_kv(layer) -> bool:
    from mlx_lm.models.cache import KVCache

    return type(layer) is KVCache


def checkpoint(cache) -> Checkpoint:
    import mlx.core as mx

    offsets = [layer.offset if is_plain_kv(layer) else None for layer in cache]
    saved = [None if is_plain_kv(layer) else copy.deepcopy(layer) for layer in cache]
    mx.eval([layer.state for layer in saved if layer is not None])
    return Checkpoint(offsets, saved)


def restore(cache, point: Checkpoint) -> None:
    import mlx.core as mx

    for i, layer in enumerate(cache):
        offset = point.offsets[i]
        if offset is not None:
            layer.trim(layer.offset - offset)
            continue
        cache[i] = copy.deepcopy(point.saved[i])
    mx.eval([layer.state for layer in cache])


def cache_kinds(cache) -> dict[str, int]:
    kinds: dict[str, int] = {}
    for layer in cache:
        kinds[type(layer).__name__] = kinds.get(type(layer).__name__, 0) + 1
    return kinds


def probe_logits(model, cache, ids):
    import mlx.core as mx

    if len(ids) > 1:
        prefill(model, cache, ids[:-1], step=512)
    logits = model(mx.array(list(ids[-1:]))[None], cache=cache)[0, -1].astype(mx.float32)
    mx.eval(logits)
    return logits


def logits_gap(a, b) -> dict[str, Any]:
    import mlx.core as mx

    top_a = np.argsort(np.array(a))[-5:].tolist()
    top_b = np.argsort(np.array(b))[-5:].tolist()
    return {
        "max_abs_diff": float(mx.max(mx.abs(a - b))),
        "argmax_equal": top_a[-1] == top_b[-1],
        "top5_overlap": len(set(top_a) & set(top_b)),
    }


def greedy_tokens(model, cache, ids, n: int) -> list[int]:
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    out: list[int] = []
    gen = generate_step(
        mx.array(list(ids)),
        model,
        max_tokens=n,
        sampler=make_sampler(temp=0.0),
        prompt_cache=cache,
        prefill_step_size=512,
    )
    for token, _ in gen:
        out.append(int(token))
    return out


def timed(fn, *args, **kwargs):
    began = time.perf_counter()
    value = fn(*args, **kwargs)
    return value, (time.perf_counter() - began) * 1000


def greedy_sampler():
    from mlx_lm.sample_utils import make_sampler

    return make_sampler(temp=0.0)


def spike_prefix_reuse(model, tok, fmt) -> dict[str, Any]:
    prefix = build_prefix(tok, fmt, "off")
    suffix = user_suffix(tok, fmt, "off", QUESTION)
    cache = new_cache(model)
    _, prefill_ms = timed(prefill, model, cache, prefix, 512)
    point = checkpoint(cache)
    cached: list[float] = []
    cached_tokens: list[int] = []
    for _ in range(3):
        restore(cache, point)
        turn = run_turn(
            model, tok, fmt, cache, suffix, "off", max_content=16, sampler=greedy_sampler()
        )
        cached.append(turn.times[0] * 1000)
        cached_tokens = turn.tokens
    fresh = new_cache(model)
    began = time.perf_counter()
    turn = run_turn(
        model, tok, fmt, fresh, prefix + suffix, "off", max_content=16, sampler=greedy_sampler()
    )
    uncached_ttft = turn.times[0] * 1000
    total_ms = (time.perf_counter() - began) * 1000
    sweep = {}
    for step in (256, 512, 1024, 2048):
        scratch = new_cache(model)
        _, ms = timed(prefill, model, scratch, prefix[:4096], step)
        sweep[str(step)] = {"ms": ms, "tok_s": 4096 / (ms / 1000)}
    return {
        "prefix_tokens": len(prefix),
        "suffix_tokens": len(suffix),
        "prefix_prefill_ms": prefill_ms,
        "cached_ttft_ms": cached,
        "uncached_ttft_ms": uncached_ttft,
        "uncached_total_ms": total_ms,
        "greedy_tokens_equal": cached_tokens == turn.tokens,
        "prefill_step_sweep_4k": sweep,
    }


def spike_kv_trim(model, tok, fmt) -> dict[str, Any]:
    import mlx.core as mx

    prefix = build_prefix(tok, fmt, "off", 16000)
    user = encode(tok, fmt.user(QUESTION))
    gen_prompt = encode(tok, fmt.generation_prompt("off"))
    cache = new_cache(model)
    prefill(model, cache, prefix + user, 512)
    native_trim = all(layer.is_trimmable() for layer in cache)
    point, checkpoint_ms = timed(checkpoint, cache)
    turn = run_turn(
        model, tok, fmt, cache, gen_prompt, "off", max_content=60, sampler=greedy_sampler()
    )
    heard_ids = encode(tok, HEARD)
    heard_turn = encode(tok, fmt.assistant(HEARD))
    _, restore_ms = timed(restore, cache, point)
    _, reprefill_ms = timed(prefill, model, cache, heard_turn, 512)
    probe = encode(tok, fmt.user("And what about replication?") + fmt.generation_prompt("off"))
    after_logits = probe_logits(model, cache, probe)
    reference = new_cache(model)
    prefill(model, reference, prefix + user + heard_turn, 512)
    ref_logits = probe_logits(model, reference, probe)
    return {
        "native_trimmable": native_trim,
        "cache_layer_kinds": cache_kinds(cache),
        "cache_bytes": cache_bytes(cache),
        "generated_before_barge_in": turn.content_tokens,
        "heard_tokens": len(heard_ids),
        "heard_turn_tokens": len(heard_turn),
        "checkpoint_ms": checkpoint_ms,
        "restore_ms": restore_ms,
        "reprefill_heard_ms": reprefill_ms,
        "barge_in_to_ready_ms": restore_ms + reprefill_ms,
        "logits_vs_fresh_prefill": logits_gap(after_logits, ref_logits),
        "cache_offset_after": max(layer.size() for layer in cache),
        "cache_offset_reference": max(layer.size() for layer in reference),
    } | {"mx_active_gb": mx.get_active_memory() / 1e9}


def cancel_trial(model, cache, ids, delay_s: float, step: int) -> dict[str, float]:
    event = threading.Event()
    marks: dict[str, float] = {}

    def fire():
        marks["set"] = time.perf_counter()
        event.set()

    timer = threading.Timer(delay_s, fire)
    began = time.perf_counter()
    timer.start()
    done = prefill(model, cache, ids, step, cancelled=event.is_set)
    marks["exit"] = time.perf_counter()
    timer.cancel()
    return {
        "delay_s": delay_s,
        "tokens_done": done,
        "latency_ms": (marks["exit"] - marks["set"]) * 1000 if "set" in marks else -1.0,
        "total_s": marks["exit"] - began,
    }


def spike_chunked_prefill(model, tok, fmt) -> dict[str, Any]:
    import mlx.core as mx

    prefix = build_prefix(tok, fmt, "off", 16000)
    chunk_ms: list[float] = []
    cache = new_cache(model)
    for start in range(0, len(prefix), 512):
        began = time.perf_counter()
        prefill(model, cache, prefix[start : start + 512], 512)
        chunk_ms.append((time.perf_counter() - began) * 1000)
    total_s = sum(chunk_ms) / 1000
    depth_probe: dict[str, float] = {}
    for step in (256, 512, 1024, 2048):
        extra = prefix[:step]
        _, ms = timed(prefill, model, cache, extra, step)
        depth_probe[str(step)] = ms
    trials = []
    rng = random.Random(7)
    for _ in range(12):
        scratch = new_cache(model)
        trials.append(cancel_trial(model, scratch, prefix, rng.uniform(0.3, total_s * 0.9), 512))
        del scratch
    resume = verify_resume(model, tok, fmt, prefix)
    return {
        "chunks": len(chunk_ms),
        "chunk_ms": summarize(chunk_ms),
        "last_8_chunk_ms": summarize(chunk_ms[-8:]),
        "chunk_ms_by_step_at_16k_depth": depth_probe,
        "cancel_latency_ms": summarize([t["latency_ms"] for t in trials]),
        "cancel_trials": trials,
        "resume_after_cancel": resume,
        "mx_peak_gb": mx.get_peak_memory() / 1e9,
    }


def verify_resume(model, tok, fmt, prefix) -> dict[str, Any]:
    ids = prefix[:4096]
    probe = encode(tok, fmt.user(QUESTION) + fmt.generation_prompt("off"))
    whole = new_cache(model)
    prefill(model, whole, ids, 512)
    reference = probe_logits(model, whole, probe)
    part = new_cache(model)
    chunks = {"n": 0}

    def cancel_after_three() -> bool:
        chunks["n"] += 1
        return chunks["n"] > 3

    done = prefill(model, part, ids, 512, cancelled=cancel_after_three)
    prefill(model, part, ids[done:], 512)
    return {
        "tokens_done_at_cancel": done,
        "cache_offset_at_cancel_multiple_of_512": done % 512 == 0,
        "logits_vs_uninterrupted": logits_gap(probe_logits(model, part, probe), reference),
    }


def token_cancel_trial(model, tok, fmt, cache, point, gen_prompt, delay_s) -> dict[str, float]:
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    restore(cache, point)
    event = threading.Event()
    marks: dict[str, float] = {}

    def fire():
        marks["set"] = time.perf_counter()
        event.set()

    timer = threading.Timer(delay_s, fire)
    gen = generate_step(
        mx.array(gen_prompt),
        model,
        max_tokens=2000,
        sampler=greedy_sampler(),
        prompt_cache=cache,
        prefill_step_size=512,
    )
    timer.start()
    count = 0
    for _token, _ in gen:
        count += 1
        if event.is_set():
            break
    marks["exit"] = time.perf_counter()
    gen.close()
    mx.synchronize()
    marks["idle"] = time.perf_counter()
    timer.cancel()
    if "set" not in marks:
        return {"tokens": count, "loop_exit_ms": -1.0, "gpu_idle_ms": -1.0}
    return {
        "tokens": count,
        "loop_exit_ms": (marks["exit"] - marks["set"]) * 1000,
        "gpu_idle_ms": (marks["idle"] - marks["set"]) * 1000,
    }


def spike_token_cancel(model, tok, fmt) -> dict[str, Any]:
    prefix = build_prefix(tok, fmt, "off", 16000)
    user = encode(tok, fmt.user(LONG_Q))
    gen_prompt = encode(tok, fmt.generation_prompt("off"))
    cache = new_cache(model)
    prefill(model, cache, prefix + user, 512)
    point = checkpoint(cache)
    rng = random.Random(11)
    trials = [
        token_cancel_trial(model, tok, fmt, cache, point, gen_prompt, rng.uniform(0.15, 1.5))
        for _ in range(40)
    ]
    valid = [t for t in trials if t["loop_exit_ms"] >= 0]
    return {
        "trials": len(trials),
        "valid": len(valid),
        "loop_exit_ms": summarize([t["loop_exit_ms"] for t in valid]),
        "gpu_idle_ms": summarize([t["gpu_idle_ms"] for t in valid]),
        "tokens_at_cancel": summarize([float(t["tokens"]) for t in valid]),
    }


LONG_Q = (
    "Please write a detailed multi-paragraph answer of at least 800 words describing how you "
    "would design a URL shortening service."
)


def mapping_case(model, tok, fmt, mode: str, cap: int | None, question: str) -> dict[str, Any]:
    prefix = build_prefix(tok, fmt, mode, 2048)
    cache = new_cache(model)
    prefill(model, cache, prefix, 512)
    suffix = user_suffix(tok, fmt, mode, question)
    turn = run_turn(
        model, tok, fmt, cache, suffix, mode, max_content=120, sampler=greedy_sampler(), cap=cap
    )
    content = [t for t, c in zip(turn.tokens, turn.is_content, strict=True) if c]
    thinking = [t for t, c in zip(turn.tokens, turn.is_content, strict=True) if not c]
    return {
        "mode": mode,
        "cap": REASONING_CAPS[mode] if cap is None else cap,
        "think_tokens": turn.think_tokens,
        "content_tokens": turn.content_tokens,
        "cap_injected": turn.injected,
        "stopped_by_eos": turn.stopped,
        "first_content_ms": (turn.first_content_s() or 0) * 1000,
        "think_head": tok.decode(thinking[:40]),
        "think_tail": tok.decode(thinking[-25:]),
        "content_head": tok.decode(content[:60]),
        "content_has_tag_leak": any(
            tag in tok.decode(content) for tag in ("<think>", "</think>", "<|channel|>")
        ),
    }


def spike_reasoning_mapping(model, tok, fmt) -> dict[str, Any]:
    cases = [mapping_case(model, tok, fmt, mode, None, QUESTION) for mode in ("off", "low", "high")]
    cases.append(mapping_case(model, tok, fmt, "high", 24, QUESTION))
    cases.append(mapping_case(model, tok, fmt, "low", 24, QUESTION))
    base = build_prefix(tok, fmt, "off", 2048)
    prefix_same = {
        f"{a}_vs_{b}": build_prefix(tok, fmt, a, 2048) == build_prefix(tok, fmt, b, 2048)
        for a, b in (("off", "low"), ("low", "high"), ("off", "high"))
    }
    return {
        "cases": cases,
        "prefix_tokens_identical_across_modes": prefix_same,
        "prefix_len": len(base),
    }


def format_matches_template(tok, fmt) -> dict[str, bool]:
    msgs = [
        {"role": "system", "content": "SYS"},
        {"role": "user", "content": "Hi there"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "Second"},
    ]
    out: dict[str, bool] = {}
    for mode in ("off", "low", "high"):
        kwargs: dict[str, Any] = (
            {"enable_thinking": mode != "off"}
            if fmt.key == "qwen36"
            else {"reasoning_effort": "low" if mode == "off" else mode}
        )
        ref = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kwargs)
        if fmt.key == "gpt-oss" and mode == "off":
            ref += "<|channel|>final<|message|>"
        mine = (
            fmt.system("SYS", mode)
            + fmt.user("Hi there")
            + fmt.assistant("Hello!")
            + fmt.user("Second")
            + fmt.generation_prompt(mode)
        )
        out[mode] = ref == mine
    return out


def spike_ttft_vs_suffix(model, tok, fmt) -> dict[str, Any]:
    prefix = build_prefix(tok, fmt, "off", 16000)
    cache = new_cache(model)
    prefill(model, cache, prefix, 512)
    point = checkpoint(cache)
    natural = encode(tok, NOTES_PATH.read_text())[30000:31000]
    rows: dict[str, Any] = {}
    for target in (10, 25, 50, 100, 200, 400):
        text = tok.decode(natural[: max(target - 8, 1)])
        suffix = encode(tok, fmt.user(text) + fmt.generation_prompt("off"))
        times = []
        for _ in range(5):
            restore(cache, point)
            turn = run_turn(
                model, tok, fmt, cache, suffix, "off", max_content=1, sampler=greedy_sampler()
            )
            times.append(turn.times[0] * 1000)
        rows[str(len(suffix))] = {"ttft_ms": times, "median_ms": sorted(times)[2]}
    return {"by_suffix_tokens": rows}


SPIKES = {
    "ttft": spike_ttft_vs_suffix,
    "mapping": spike_reasoning_mapping,
    "prefix": spike_prefix_reuse,
    "trim": spike_kv_trim,
    "chunked": spike_chunked_prefill,
    "token_cancel": spike_token_cancel,
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--only", nargs="*", choices=list(SPIKES))
    args = parser.parse_args()
    fmt = FORMATS[args.model]
    model, tok, load_s = load_llm(args.model)
    free_model_memory()
    payload: dict[str, Any] = {
        "model": MODELS[args.model],
        "load_s": load_s,
        "format_matches_template": format_matches_template(tok, fmt),
    }
    for name in args.only or list(SPIKES):
        began = time.perf_counter()
        payload[name] = SPIKES[name](model, tok, fmt)
        payload[name]["spike_wall_s"] = time.perf_counter() - began
        free_model_memory()
        save_partial(f"spike-{args.model}", payload)
        print(f"{args.model} {name} done in {time.perf_counter() - began:.0f}s", flush=True)
    print(f"wrote {write_result(f'spike-{args.model}', payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

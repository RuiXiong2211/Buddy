import argparse
import time
from typing import Any

from bench.llm_common import (
    FORMATS,
    GB,
    MODELS,
    RssSampler,
    build_prefix,
    cache_bytes,
    cache_tokens,
    free_model_memory,
    load_llm,
    load_stack,
    make_sampler,
    new_cache,
    prefill,
    run_turn,
    save_partial,
    snapshot,
    summarize,
    toks_per_s,
    user_suffix,
    vm_delta,
)
from voice_agent.ops.stamp import write_result

GO_MEMORY_GB = 25.0
GO_TOK_S = 30.0
GO_TOK_S_P95 = 25.0
GO_TTFT_MS = 200.0
MODES = ("off", "low", "high")
MAX_CONTENT = {"off": 200, "low": 200, "high": 400}


def one_run(model, tokenizer, key: str, mode: str, stack_active_gb: float) -> dict[str, Any]:
    import mlx.core as mx

    fmt = FORMATS[key]
    free_model_memory()
    mx.reset_peak_memory()
    before = snapshot()
    prefix = build_prefix(tokenizer, fmt, mode)
    suffix = user_suffix(tokenizer, fmt, mode)
    cache = new_cache(model)
    with RssSampler() as rss:
        began = time.perf_counter()
        prefill(model, cache, prefix, step=512)
        prefill_s = time.perf_counter() - began
        after_prefill = snapshot()
        kv_gb = cache_bytes(cache) / GB
        turn = run_turn(
            model, tokenizer, fmt, cache, suffix, mode,
            max_content=MAX_CONTENT[mode], sampler=make_sampler(),
        )  # fmt: skip
    after = snapshot()
    content = turn.content_latencies_ms()
    think = turn.think_latencies_ms()
    first_content = turn.first_content_s()
    return {
        "mode": mode,
        "prefix_tokens": len(prefix),
        "suffix_tokens": len(suffix),
        "prefill_s": prefill_s,
        "prefill_tok_s": len(prefix) / prefill_s,
        "kv_cache_gb_after_prefill": kv_gb,
        "cache_tokens_after_turn": cache_tokens(cache),
        "ttft_first_token_ms": turn.times[0] * 1000 if turn.times else None,
        "ttft_first_content_ms": first_content * 1000 if first_content is not None else None,
        "think_tokens": turn.think_tokens,
        "content_tokens": turn.content_tokens,
        "injected_cap": turn.injected,
        "stopped_by_eos": turn.stopped,
        "content_decode": toks_per_s(content),
        "content_latency_ms": summarize(content),
        "think_decode": toks_per_s(think),
        "mx_peak_gb": after["mx_peak_gb"],
        "mx_peak_attributable_gb": after["mx_peak_gb"] - stack_active_gb,
        "mx_active_gb_after_prefill": after_prefill["mx_active_gb"],
        "mx_active_gb_end": after["mx_active_gb"],
        "mx_cache_pool_gb_end": after["mx_cache_gb"],
        "rss_peak_gb": rss.peak_gb,
        "rss_end_gb": after["rss_gb"],
        "vm_delta": vm_delta(before, after),
        "process_pageins_delta": after["process_pageins"] - before["process_pageins"],
        "swap_used_mb_before": before["swap_used_mb"],
        "swap_used_mb_after": after["swap_used_mb"],
        "free_percentage_before": before["free_percentage"],
        "free_percentage_after": after["free_percentage"],
        "text_head": tokenizer.decode(
            [t for t, c in zip(turn.tokens, turn.is_content, strict=True) if c][:60]
        ),
    }


def go_verdict(runs: list[dict], weights_gb: float) -> dict[str, Any]:
    off = [r for r in runs if r["mode"] == "off"]
    peaks = [r["mx_peak_attributable_gb"] for r in runs]
    swapouts = sum(r["vm_delta"]["swapouts"] for r in runs)
    means = [r["content_decode"]["mean_tok_s"] for r in off if r["content_decode"]]
    p95 = [r["content_decode"]["tok_s_at_p95_latency"] for r in off if r["content_decode"]]
    ttft = [r["ttft_first_token_ms"] for r in off]
    return {
        "weights_gb": weights_gb,
        "max_attributable_peak_gb": max(peaks),
        "total_swapouts": swapouts,
        "memory_pass": max(peaks) <= GO_MEMORY_GB and swapouts == 0,
        "min_mean_tok_s_off": min(means),
        "min_tok_s_at_p95_off": min(p95),
        "decode_pass": min(means) >= GO_TOK_S and min(p95) >= GO_TOK_S_P95,
        "max_ttft_off_ms": max(ttft),
        "ttft_pass": max(ttft) <= GO_TTFT_MS,
    }


def run(key: str, repeats: int, warm_depth: bool) -> dict[str, Any]:
    import mlx.core as mx

    payload: dict[str, Any] = {
        "model": MODELS[key],
        "repeats": repeats,
        "warm_depth": warm_depth,
        "runs": [],
    }
    payload["baseline"] = snapshot()
    stack = load_stack()
    payload["stack_load_s"] = stack.load_s
    payload["after_stack"] = snapshot()
    stack_active_gb = payload["after_stack"]["mx_active_gb"]
    model, tokenizer, load_s = load_llm(key)
    free_model_memory()
    payload["llm_load_s"] = load_s
    payload["after_llm_load"] = snapshot()
    weights_gb = payload["after_llm_load"]["mx_active_gb"] - stack_active_gb
    payload["llm_weights_gb"] = weights_gb
    warm = new_cache(model)
    prefill(model, warm, build_prefix(tokenizer, FORMATS[key], "off", 2048), step=512)
    run_turn(
        model, tokenizer, FORMATS[key], warm, user_suffix(tokenizer, FORMATS[key], "off"), "off",
        max_content=16, sampler=make_sampler(),
    )  # fmt: skip
    del warm
    if warm_depth:
        one_run(model, tokenizer, key, "off", stack_active_gb)
    mx.reset_peak_memory()
    for rep in range(repeats):
        for mode in MODES:
            result = one_run(model, tokenizer, key, mode, stack_active_gb)
            result["rep"] = rep
            payload["runs"].append(result)
            save_partial(f"llm-gonogo-{key}-{warm_depth}", payload)
            print(
                f"{key} rep{rep} {mode}: ttft {result['ttft_first_token_ms']:.0f} ms, "
                f"tok/s {result['content_decode'].get('mean_tok_s', 0):.1f}, "
                f"peak {result['mx_peak_attributable_gb']:.1f} GB, "
                f"swapouts {result['vm_delta']['swapouts']}",
                flush=True,
            )
    payload["final"] = snapshot()
    payload["go"] = go_verdict(payload["runs"], weights_gb)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(MODELS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warm-depth", action="store_true")
    args = parser.parse_args()
    payload = run(args.model, args.repeats, args.warm_depth)
    suffix = "-warm" if args.warm_depth else ""
    path = write_result(f"llm-gonogo-{args.model}{suffix}", payload)
    print(f"wrote {path}")
    print(payload["go"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
import itertools
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from bench.llm_common import (
    FORMATS,
    KOKORO_MLX_ID,
    LONG_ANSWER_PROMPT,
    MODELS,
    build_prefix,
    clause_ready,
    encode,
    free_model_memory,
    load_llm,
    new_cache,
    prefill,
    snapshot,
    summarize,
    toks_per_s,
)
from bench.spike_llm import checkpoint, restore
from bench.tts_bench import CLAUSES, load_onnx, time_mlx, time_onnx
from voice_agent.ops.stamp import write_result

DECODE_TOKENS = 250
REPS = 3


def decode(
    model, tok, cache, gen_prompt, on_clause: Callable[[str], None] | None
) -> dict[str, Any]:
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.sample_utils import make_sampler

    times: list[float] = []
    stalls: list[float] = []
    pending = ""
    began = time.perf_counter()
    gen = generate_step(
        mx.array(gen_prompt),
        model,
        max_tokens=DECODE_TOKENS,
        sampler=make_sampler(temp=0.0),
        prompt_cache=cache,
        prefill_step_size=512,
    )
    for token, _ in gen:
        times.append(time.perf_counter())
        pending += tok.decode([token])
        if on_clause and clause_ready(pending):
            before = time.perf_counter()
            on_clause(pending.strip())
            stalls.append((time.perf_counter() - before) * 1000)
            pending = ""
    total_s = time.perf_counter() - began
    gaps = [(b - a) * 1000 for a, b in zip(times, times[1:], strict=False)]
    stall_total_ms = sum(stalls)
    pure = (total_s * 1000 - times_first_ms(times, began) - stall_total_ms) / 1000
    return {
        "tokens": len(times),
        "wall_s": total_s,
        "effective_tok_s": (len(times) - 1) / (times[-1] - times[0]),
        "decode_only_tok_s": (len(times) - 1) / pure if pure > 0 else None,
        "gap_ms": summarize(gaps),
        "token_rates": toks_per_s(gaps),
        "clauses": len(stalls),
        "tts_stall_ms": summarize(stalls),
    }


def times_first_ms(times: list[float], began: float) -> float:
    return (times[0] - began) * 1000


def tts_loop(synth: Callable[[str], dict[str, float]], stop: threading.Event, rows: list, errors):
    try:
        for clause in itertools.cycle(CLAUSES):
            if stop.is_set():
                return
            rows.append(synth(clause))
    except Exception as error:
        errors.append(f"{type(error).__name__}: {error}")


def run_scenario(name, model, tok, cache, point, gen_prompt, serial=None, concurrent=None):
    restore(cache, point)
    rows: list[dict[str, float]] = []
    errors: list[str] = []
    stop = threading.Event()
    thread = None
    if concurrent:
        thread = threading.Thread(target=tts_loop, args=(concurrent, stop, rows, errors))
        thread.start()
        time.sleep(0.5)
    on_clause: Callable[[str], None] | None = None
    if serial:
        on_clause = lambda text: rows.append(serial(text))  # noqa: E731

    try:
        result = decode(model, tok, cache, gen_prompt, on_clause)
    finally:
        stop.set()
        if thread:
            thread.join()
    result["scenario"] = name
    result["tts_first_ms"] = summarize([r["first_ms"] for r in rows])
    result["tts_rtf"] = summarize([r["rtf"] for r in rows])
    result["tts_calls"] = len(rows)
    result["errors"] = errors
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=list(MODELS))
    args = parser.parse_args()
    from huggingface_hub import snapshot_download
    from mlx_audio.tts.utils import load_model

    fmt = FORMATS[args.model]
    model, tok, _ = load_llm(args.model)
    kokoro = load_model(Path(snapshot_download(KOKORO_MLX_ID, local_files_only=True)))
    onnx, providers = load_onnx("CPUExecutionProvider")
    for clause in CLAUSES[:3]:
        time_mlx(kokoro, clause)
        time_onnx(onnx, clause)
    free_model_memory()
    cache = new_cache(model)
    prefix = build_prefix(tok, fmt, "off", 16000) + encode(tok, fmt.user(LONG_ANSWER_PROMPT))
    prefill(model, cache, prefix, 512)
    point = checkpoint(cache)
    gen_prompt = encode(tok, fmt.generation_prompt("off"))
    mlx_synth = lambda text: time_mlx(kokoro, text)  # noqa: E731
    onnx_synth = lambda text: time_onnx(onnx, text)  # noqa: E731
    scenarios = {
        "A_llm_only": {},
        "B_mlx_tts_serialized_same_thread": {"serial": mlx_synth},
        "C_mlx_tts_concurrent_thread": {"concurrent": mlx_synth},
        "D_onnx_cpu_tts_concurrent_thread": {"concurrent": onnx_synth},
        "E_onnx_cpu_tts_serialized_same_thread": {"serial": onnx_synth},
    }
    idle_tts = [time_mlx(kokoro, c) for c in CLAUSES[:20]]
    payload: dict[str, Any] = {
        "model": MODELS[args.model],
        "context_tokens": len(prefix),
        "decode_tokens": DECODE_TOKENS,
        "onnx_providers": providers,
        "mlx_tts_idle_gpu_llm_resident_first_ms": summarize([r["first_ms"] for r in idle_tts]),
        "mlx_tts_idle_gpu_llm_resident_rtf": summarize([r["rtf"] for r in idle_tts]),
        "runs": [],
    }
    for rep in range(REPS):
        for name, kwargs in scenarios.items():
            result = run_scenario(name, model, tok, cache, point, gen_prompt, **kwargs)
            result["rep"] = rep
            payload["runs"].append(result)
            print(
                f"{name} rep{rep}: eff {result['effective_tok_s']:.1f} tok/s, "
                f"decode-only {result['decode_only_tok_s']:.1f}, "
                f"gap p95 {result['gap_ms']['p95']:.1f} ms, clauses {result['clauses']}, "
                f"tts calls {result['tts_calls']}, errors {result['errors']}",
                flush=True,
            )
    payload["final"] = snapshot()
    print(f"wrote {write_result(f'tts-interleave-{args.model}', payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

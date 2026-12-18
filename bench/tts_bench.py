import asyncio
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from bench.llm_common import (
    KOKORO_MLX_ID,
    KOKORO_ONNX_ID,
    VOICE,
    SileroVad,
    snapshot,
    summarize,
    synth_mlx,
)
from voice_agent.ops.stamp import write_result

CLAUSES = [
    "Sure, let's start with the requirements.",
    "How many users do you expect on day one?",
    "That sounds reasonable, but what happens when the primary fails?",
    "Walk me through the write path.",
    "Okay, and how would you shard that table?",
    "I like that you called out the hot partition problem.",
    "Let's talk about consistency for a moment.",
    "What would you cache, and for how long?",
    "Good point about the thundering herd.",
    "Can you estimate the storage needed per year?",
    "Let me push back on that a little.",
    "Why a queue rather than a direct call?",
    "How do you handle retries without duplicates?",
    "That is a fair trade-off to make here.",
    "What does the failure mode look like for the client?",
    "Thanks, that makes the data model much clearer.",
    "Now, suppose traffic doubles overnight.",
    "Which metrics would you alert on first?",
    "Tell me more about the id generation scheme.",
    "I would want to see a back of the envelope number there.",
    "So the read replicas lag by a few hundred milliseconds.",
    "Great, let's move on to the API design.",
    "How would you version the endpoints?",
    "Interesting, what is the downside of that approach?",
    "And finally, how would you roll this out safely?",
    "That wraps up the main design, nicely done.",
]
PASSES = 3
WINDOWS = 10240


def time_mlx(kokoro, clause: str) -> dict[str, float]:
    began = time.perf_counter()
    first = 0.0
    samples = 0
    for result in kokoro.generate(text=clause, voice=VOICE, speed=1.0, lang_code="a"):
        audio = np.array(result.audio, dtype=np.float32).reshape(-1)
        if not samples:
            first = time.perf_counter() - began
        samples += len(audio)
    total = time.perf_counter() - began
    return stats_row(first, total, samples, 24000)


def time_onnx(kokoro, clause: str) -> dict[str, float]:
    began = time.perf_counter()
    audio, rate = kokoro.create(clause, voice=VOICE, speed=1.0, lang="en-us")
    total = time.perf_counter() - began
    return stats_row(total, total, len(audio), rate)


def time_onnx_stream(kokoro, clause: str) -> dict[str, float]:
    async def go() -> dict[str, float]:
        began = time.perf_counter()
        first = 0.0
        samples = 0
        rate = 24000
        async for audio, _rate in kokoro.create_stream(clause, voice=VOICE, lang="en-us"):
            if not samples:
                first = time.perf_counter() - began
            samples += len(audio)
        return stats_row(first, time.perf_counter() - began, samples, rate)

    return asyncio.run(go())


def stats_row(first_s: float, total_s: float, samples: int, rate: int) -> dict[str, float]:
    audio_s = samples / rate
    return {
        "first_ms": first_s * 1000,
        "total_ms": total_s * 1000,
        "audio_s": audio_s,
        "rtf": total_s / audio_s if audio_s else float("nan"),
    }


def run_clauses(fn: Callable[[Any, str], dict[str, float]], engine) -> dict[str, Any]:
    for clause in CLAUSES[:3]:
        fn(engine, clause)
    rows = [fn(engine, clause) for _ in range(PASSES) for clause in CLAUSES]
    return {
        "clauses": len(CLAUSES),
        "passes": PASSES,
        "samples": len(rows),
        "first_chunk_ms": summarize([r["first_ms"] for r in rows]),
        "total_ms": summarize([r["total_ms"] for r in rows]),
        "audio_s": summarize([r["audio_s"] for r in rows]),
        "rtf": summarize([r["rtf"] for r in rows]),
    }


def load_onnx(provider: str):
    import onnxruntime as ort
    from huggingface_hub import snapshot_download
    from kokoro_onnx import Kokoro

    path = snapshot_download(KOKORO_ONNX_ID, local_files_only=True)
    session = ort.InferenceSession(f"{path}/kokoro-v1.0.onnx", providers=[provider])
    return Kokoro.from_session(session, f"{path}/voices-v1.0.bin"), session.get_providers()


def bench_kokoro() -> dict[str, Any]:
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx_audio.tts.utils import load_model

    out: dict[str, Any] = {}
    mx.reset_peak_memory()
    kokoro = load_model(Path(snapshot_download(KOKORO_MLX_ID, local_files_only=True)))
    out["mlx_audio"] = run_clauses(time_mlx, kokoro)
    out["mlx_audio"]["mx_peak_gb"] = mx.get_peak_memory() / 1e9
    for provider in ("CPUExecutionProvider", "CoreMLExecutionProvider"):
        try:
            engine, active = load_onnx(provider)
            out[f"kokoro_onnx_{provider}"] = {
                "active_providers": active,
                "create": run_clauses(time_onnx, engine),
                "create_stream": run_clauses(time_onnx_stream, engine),
            }
        except Exception as error:
            out[f"kokoro_onnx_{provider}"] = {"error": f"{type(error).__name__}: {error}"}
    return out


def vad_audio(n_windows: int) -> np.ndarray:
    import soxr
    from huggingface_hub import snapshot_download
    from mlx_audio.tts.utils import load_model

    kokoro = load_model(Path(snapshot_download(KOKORO_MLX_ID, local_files_only=True)))
    speech = np.concatenate([synth_mlx(kokoro, c) for c in CLAUSES[:12]])
    pcm = soxr.resample(speech, 24000, 16000).astype(np.float32)
    needed = n_windows * 512
    return np.tile(pcm, needed // len(pcm) + 1)[:needed]


def time_windows(call: Callable[[np.ndarray], Any], audio: np.ndarray) -> tuple[list[float], int]:
    times: list[float] = []
    voiced = 0
    for i in range(0, len(audio) - 511, 512):
        window = audio[i : i + 512]
        began = time.perf_counter_ns()
        prob = float(call(window))
        times.append((time.perf_counter_ns() - began) / 1e6)
        voiced += prob > 0.5
    return times, voiced


def bench_silero() -> dict[str, Any]:
    import torch
    from silero_vad import load_silero_vad

    audio = vad_audio(WINDOWS)
    direct = SileroVad()
    for i in range(200):
        direct(audio[i * 512 : (i + 1) * 512])
    direct.reset()
    times, voiced = time_windows(direct, audio)
    wrapper = load_silero_vad(onnx=True)
    wrapper_times, wrapper_voiced = time_windows(
        lambda w: wrapper(torch.from_numpy(w), 16000), audio
    )
    return {
        "windows": len(times),
        "audio_s": len(times) * 0.032,
        "direct_ort_1thread_ms": summarize(times),
        "direct_voiced_fraction": voiced / len(times),
        "silero_pip_wrapper_torch_ms": summarize(wrapper_times),
        "wrapper_voiced_fraction": wrapper_voiced / len(wrapper_times),
        "over_1ms_direct": sum(t > 1.0 for t in times),
        "over_1ms_wrapper": sum(t > 1.0 for t in wrapper_times),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", choices=["kokoro", "silero"])
    args = parser.parse_args()
    only = args.only or ["kokoro", "silero"]
    payload: dict[str, Any] = {"baseline": snapshot()}
    if "kokoro" in only:
        payload["kokoro"] = bench_kokoro()
        print(payload["kokoro"]["mlx_audio"]["first_chunk_ms"], flush=True)
    if "silero" in only:
        payload["silero"] = bench_silero()
        print(payload["silero"]["direct_ort_1thread_ms"], flush=True)
    payload["final"] = snapshot()
    print(f"wrote {write_result('tts-bench', payload)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

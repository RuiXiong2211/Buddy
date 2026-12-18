import argparse
import asyncio
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psutil

from bench.llm_common import (
    GB,
    RssSampler,
    free_model_memory,
    free_percentage,
    postgres_rss_gb,
    snapshot,
    summarize,
    swap_used_mb,
    vm_counters,
    vm_delta,
)
from bench.llm_memory import SystemSampler, used_gb
from bench.p1_harness import FRAME_BYTES, FRAME_MS, load_wav_16k_pcm, slice_20ms_frames
from voice_agent.app_main import ModelBundle, build_real_models
from voice_agent.config.modes import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.fakes import (
    FakeFinalSTT,
    FakeLLM,
    FakeStreamingSTT,
    FakeTTS,
    FakeVAD,
)
from voice_agent.ops.stamp import RESULTS_DIR, write_result
from voice_agent.protocol.codec import AudioFrame
from voice_agent.session.controller import TurnController
from voice_agent.session.latency import TurnLatencyLogger

DEFAULT_CLIP = Path(__file__).resolve().parent / "fixtures" / "own-speech-65s.wav"
DEFAULT_ASR_DURATIONS = (5, 10, 15)
SAMPLE_RATE = 16000


def _fake_snapshot() -> dict[str, Any]:
    return {
        "mx_active_gb": 0.0,
        "mx_peak_gb": 0.0,
        "mx_cache_gb": 0.0,
        "rss_gb": psutil.Process().memory_info().rss / GB,
        "process_pageins": psutil.Process().memory_info().pageins,
        "postgres_rss_gb": postgres_rss_gb(),
        "vm": vm_counters(),
        "swap_used_mb": swap_used_mb(),
        "free_percentage": free_percentage(),
    }


def _slice_clip_seconds(pcm_16k: bytes, seconds: int) -> bytes:
    needed = seconds * SAMPLE_RATE * 2
    if not pcm_16k:
        return b"\x00" * needed
    if len(pcm_16k) >= needed:
        return pcm_16k[:needed]
    repeats = (needed // len(pcm_16k)) + 1
    return (pcm_16k * repeats)[:needed]


async def measure_qwen_asr_clips(
    final_stt: Any,
    pcm_16k: bytes,
    *,
    hotwords: tuple[str, ...],
    durations_s: Sequence[int] = DEFAULT_ASR_DURATIONS,
    repeats: int = 3,
) -> dict[str, Any]:
    warmup_pcm = _slice_clip_seconds(pcm_16k, 2)
    await final_stt.transcribe(warmup_pcm, hotwords=hotwords)
    by_duration: dict[str, Any] = {}
    for sec in durations_s:
        clip = _slice_clip_seconds(pcm_16k, sec)
        latencies_ms: list[float] = []
        last_text = ""
        for _ in range(repeats):
            began = time.perf_counter()
            last_text = await final_stt.transcribe(clip, hotwords=hotwords)
            latencies_ms.append((time.perf_counter() - began) * 1000.0)
        stats = summarize(latencies_ms)
        p50_s = stats.get("p50", 0.0) / 1000.0
        by_duration[f"{sec}s"] = {
            "duration_s": sec,
            "latency_ms": stats,
            "rtf_p50": p50_s / sec if sec > 0 else 0.0,
            "sample_text": last_text[:200],
        }
    return by_duration


async def run_injected_turns(
    bundle: ModelBundle,
    pcm_16k: bytes,
    *,
    turns: int = 30,
    turn_speech_s: float = 2.0,
    latency_jsonl: Path | None = None,
    fake_mode: bool = False,
) -> dict[str, Any]:
    mode = load_modes()["system_design"]
    latency_logger = TurnLatencyLogger(latency_jsonl, session_id="stt3-turns")
    ctrl_ref: list[TurnController] = []

    def on_audio(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            ctrl_ref[0].submit_playback_ack(frame.turn_id, frame.ts_ms, last_chunk_idx=frame.seq)

    bundle.vad.reset()
    await bundle.streaming_stt.reset()
    await bundle.llm.reset()
    ctrl = TurnController(
        mode=mode,
        vad=bundle.vad,
        streaming_stt=bundle.streaming_stt,
        final_stt=bundle.final_stt,
        llm=bundle.llm,
        tts=bundle.tts,
        headphones=True,
        on_audio_down=on_audio,
        on_turn_latency=latency_logger.record,
    )
    ctrl_ref.append(ctrl)
    await ctrl.start()

    seg_bytes = int(turn_speech_s * SAMPLE_RATE) * 2
    hangover_ms = mode.vad_hangover_ms + 160
    for idx in range(turns):
        if fake_mode:
            turn_pcm = b"\x00" * (FRAME_BYTES * 8)
            frames = slice_20ms_frames(turn_pcm, trailing_silence_ms=hangover_ms)
        else:
            start = (idx * seg_bytes) % max(1, len(pcm_16k) - seg_bytes)
            turn_pcm = pcm_16k[start : start + seg_bytes]
            frames = slice_20ms_frames(turn_pcm, trailing_silence_ms=hangover_ms)
        for chunk in frames:
            await ctrl.handle_audio_up(chunk, frame_ms=FRAME_MS)
        await ctrl.wait_for_turn()
    await ctrl.end()

    records = [rec.to_dict() for rec in latency_logger.records]
    eos_to_audio = [
        r["end_of_speech_to_first_audio_ms"]
        for r in records
        if r["end_of_speech_to_first_audio_ms"] is not None
    ]
    stt_ms = [r["stt_final_ms"] for r in records if r["stt_final_ms"] is not None]
    llm_ttft_ms = [r["llm_ttft_ms"] for r in records if r["llm_ttft_ms"] is not None]
    tts_first_ms = [r["tts_first_chunk_ms"] for r in records if r["tts_first_chunk_ms"] is not None]
    return {
        "requested_turns": turns,
        "completed_turns": len(records),
        "end_of_speech_to_first_audio_ms": summarize(eos_to_audio),
        "stt_final_ms": summarize(stt_ms),
        "llm_ttft_ms": summarize(llm_ttft_ms),
        "tts_first_chunk_ms": summarize(tts_first_ms),
        "turns": records,
    }


async def _build_fake_bundle(turns: int) -> ModelBundle:
    worker = GpuWorker()
    per_turn_windows = [0.9] * 5 + [0.1] * 27
    vad = FakeVAD(per_turn_windows * (turns + 2), default_prob=0.1)
    return ModelBundle(
        worker=worker,
        vad=vad,
        streaming_stt=FakeStreamingSTT(worker, words=("we", "shard", "with", "kafka")),
        final_stt=FakeFinalSTT(worker, transcripts=("We shard with ah Kafka.",)),
        llm=FakeLLM(worker, responses=("Good point. What about replication lag?",)),
        tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
    )


def _load_measurement_pcm(clip_path: Path, *, fake: bool) -> bytes:
    if fake and not clip_path.is_file():
        return b"\x00" * (SAMPLE_RATE * 2 * 2)
    return load_wav_16k_pcm(clip_path)


async def run_measurement(
    *,
    clip_path: Path = DEFAULT_CLIP,
    turns: int = 30,
    asr_repeats: int = 3,
    warm_up_tokens: int = 16000,
    fake: bool = False,
    latency_jsonl: Path | None = None,
) -> dict[str, Any]:
    pcm_16k = _load_measurement_pcm(clip_path, fake=fake)
    snap_fn = _fake_snapshot if fake else snapshot
    mode = load_modes()["system_design"]

    baseline_used_gb = used_gb()
    before = snap_fn()
    if not fake:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        import mlx.core as mx

        mx.reset_peak_memory()

    bundle: ModelBundle | None = None
    with SystemSampler() as sys_sampler, RssSampler() as rss_sampler:
        load_began = time.perf_counter()
        if fake:
            bundle = await _build_fake_bundle(turns)
        else:
            bundle = await build_real_models(warm_up_tokens=warm_up_tokens)
            free_model_memory()
        load_and_warmup_s = time.perf_counter() - load_began
        after_load = snap_fn()
        asr_clips = await measure_qwen_asr_clips(
            bundle.final_stt,
            pcm_16k,
            hotwords=mode.hotwords,
            durations_s=DEFAULT_ASR_DURATIONS,
            repeats=asr_repeats,
        )
        turn_stats = await run_injected_turns(
            bundle,
            pcm_16k,
            turns=turns,
            latency_jsonl=latency_jsonl,
            fake_mode=fake,
        )
        after_run = snap_fn()

    if bundle is not None:
        bundle.close()

    return {
        "task": "stt3",
        "mode": "fake" if fake else "real",
        "clip": str(clip_path),
        "load_and_warmup_s": load_and_warmup_s,
        "system_used_baseline_gb": baseline_used_gb,
        "before": before,
        "after_load": after_load,
        "after_run": after_run,
        "memory_peak": {
            **sys_sampler.report(),
            "rss_sampler_peak_gb": rss_sampler.peak_gb,
            "mx_active_after_load_gb": after_load["mx_active_gb"],
            "mx_peak_gb": after_run["mx_peak_gb"],
        },
        "vm_delta": vm_delta(before, after_run),
        "swap_used_mb": {
            "before": before["swap_used_mb"],
            "after": after_run["swap_used_mb"],
        },
        "qwen_asr_clips": asr_clips,
        "injected_turns": turn_stats,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="STT-3 full-stack memory and latency benchmark")
    parser.add_argument("--clip", type=Path, default=DEFAULT_CLIP)
    parser.add_argument("--turns", type=int, default=30)
    parser.add_argument("--asr-repeats", type=int, default=3)
    parser.add_argument("--warm-up-tokens", type=int, default=16000)
    parser.add_argument("--fake", action="store_true")
    parser.add_argument("--no-write", action="store_true")
    parser.add_argument("--latency-jsonl", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    ts = time.strftime("%Y%m%dT%H%M%S%z")
    latency_jsonl = args.latency_jsonl
    if latency_jsonl is None and not args.no_write:
        suffix = "-fake" if args.fake else ""
        latency_jsonl = RESULTS_DIR / f"stt3{suffix}-turns-{ts}.jsonl"
    payload = asyncio.run(
        run_measurement(
            clip_path=args.clip,
            turns=args.turns,
            asr_repeats=args.asr_repeats,
            warm_up_tokens=args.warm_up_tokens,
            fake=args.fake,
            latency_jsonl=latency_jsonl,
        )
    )
    if not args.no_write:
        name = "stt3-fake" if args.fake else "stt3"
        path = write_result(name, payload)
        print(f"wrote {path}")
    print(
        json.dumps(
            {
                "mode": payload["mode"],
                "completed_turns": payload["injected_turns"]["completed_turns"],
                "eos_to_audio_ms": payload["injected_turns"]["end_of_speech_to_first_audio_ms"],
                "vm_delta": payload["vm_delta"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

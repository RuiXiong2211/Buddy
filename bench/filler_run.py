import argparse
import json
import shutil
import sys
import time
import wave
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from bench.filler_score import (
    SCRIPT_PATH,
    Word,
    evaluate,
    group_tokens,
    parse_reference,
    whisper_words,
    words_to_json,
)

CLIP = Path(__file__).resolve().parent / "fixtures" / "fillers-60s.wav"
MODEL_IDS = {
    "parakeet": "mlx-community/parakeet-tdt-0.6b-v2",
    "nemotron": "mlx-community/nemotron-3.5-asr-streaming-0.6b-8bit",
}
NEMOTRON_LEFT_CONTEXT = 56
SAMPLE_RATE = 16000
FRAME_MS = 80
FINALIZE_TARGET_MS = (50, 100)


def latency_stats(values_ms: Sequence[float]) -> dict:
    if not values_ms:
        return {"count": 0}
    arr = np.asarray(values_ms, dtype=np.float64)
    return {
        "count": len(arr),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "max_ms": float(arr.max()),
    }


def chunk_bounds(total: int, size: int) -> list[tuple[int, int]]:
    return [(i, min(i + size, total)) for i in range(0, total, size)]


def preflight(clip: Path, model_id: str) -> str | None:
    if not clip.is_file():
        return (
            f"Missing clip: {clip}\n"
            "Record it in QuickTime (read bench/filler_script.md) and convert it, see DR-002."
        )
    if shutil.which("ffmpeg") is None:
        return "ffmpeg is not on PATH (parakeet-mlx needs it for the offline decode)."
    if Path(model_id).is_dir():
        return None
    from huggingface_hub import try_to_load_from_cache

    for name in ("config.json", "model.safetensors"):
        cached = try_to_load_from_cache(model_id, name)
        if not isinstance(cached, str):
            return f"Model not downloaded: {model_id} ({name} not in the Hugging Face cache)."
    return None


def read_clip(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise SystemExit(f"{path}: expected 16-bit PCM WAV")
        rate, channels = wav.getframerate(), wav.getnchannels()
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    audio = pcm.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768.0
    if rate == SAMPLE_RATE:
        return audio
    import soxr

    return soxr.resample(audio, rate, SAMPLE_RATE)


def tokens_to_words(tokens) -> list[Word]:
    return group_tokens([(t.text, round(t.start * 1000), round(t.end * 1000)) for t in tokens])


def run_streaming(model, audio: np.ndarray, right_context: int, chunk_ms: int) -> dict:
    import mlx.core as mx

    size = SAMPLE_RATE * chunk_ms // 1000
    chunk_latencies: list[float] = []
    partials: list[dict] = []
    last_text = ""
    with model.transcribe_stream(context_size=(256, right_context)) as stream:
        for start, end in chunk_bounds(len(audio), size):
            began = time.perf_counter()
            stream.add_audio(mx.array(audio[start:end]))
            chunk_latencies.append((time.perf_counter() - began) * 1000)
            text = stream.result.text
            if text != last_text:
                partials.append({"audio_ms": end * 1000 // SAMPLE_RATE, "text": text})
                last_text = text
        flush = mx.zeros(right_context * FRAME_MS * SAMPLE_RATE // 1000)
        began = time.perf_counter()
        stream.add_audio(flush)
        final_text = stream.result.text
        finalize_ms = (time.perf_counter() - began) * 1000
        words = tokens_to_words(stream.finalized_tokens + stream.draft_tokens)
    return {
        "words": words,
        "text": final_text,
        "finalize_ms": finalize_ms,
        "chunk_latency": latency_stats(chunk_latencies),
        "partial_updates": len(partials),
        "partials": partials,
    }


def nemotron_finalize_ms(model, audio: np.ndarray, delay_ms: int) -> float:
    session = model.create_streaming_session(transcription_delay_ms=delay_ms, language="en-US")
    for start, end in chunk_bounds(len(audio), SAMPLE_RATE * 160 // 1000):
        session.feed(audio[start:end])
        while session.step():
            pass
    session.close()
    began = time.perf_counter()
    while not session.done:
        session.step()
    return (time.perf_counter() - began) * 1000


def run_nemotron_streaming(model, clip: Path, audio: np.ndarray, delay_ms: int) -> dict:
    context = [NEMOTRON_LEFT_CONTEXT, delay_ms // FRAME_MS - 1]
    chunk_latencies: list[float] = []
    partials: list[dict] = []
    last_text = ""
    result = None
    previous = time.perf_counter()
    for result in model.stream_generate(clip, language="en-US", att_context_size=context):
        now = time.perf_counter()
        chunk_latencies.append((now - previous) * 1000)
        previous = now
        if result.text != last_text:
            partials.append({"text": result.text})
            last_text = result.text
    if result is None:
        raise SystemExit(f"{clip}: nemotron produced no result")
    tokens = [t for sentence in result.sentences for t in sentence.tokens]
    return {
        "words": tokens_to_words(tokens),
        "text": result.text,
        "finalize_ms": nemotron_finalize_ms(model, audio, delay_ms),
        "chunk_latency": latency_stats(chunk_latencies),
        "partial_updates": len(partials),
        "partials": partials,
    }


def run_offline(model, clip: Path, engine: str = "parakeet") -> dict:
    began = time.perf_counter()
    result = (
        model.generate(clip, language="en-US") if engine == "nemotron" else model.transcribe(clip)
    )
    elapsed_ms = (time.perf_counter() - began) * 1000
    tokens = [t for sentence in result.sentences for t in sentence.tokens]
    return {"words": tokens_to_words(tokens), "text": result.text, "decode_ms": elapsed_ms}


def build_payload(args, audio: np.ndarray, streams: list[dict], offline: dict) -> dict:
    ref = parse_reference(SCRIPT_PATH.read_text())
    whisper = None
    if args.whisper:
        whisper = whisper_words(json.loads(args.whisper.read_text()))
    streaming = evaluate(ref, streams[0]["words"], whisper)
    finalize = [s["finalize_ms"] for s in streams]
    return {
        "task": "filler",
        "engine": args.engine,
        "model": args.model,
        "delay_ms": args.delay_ms if args.engine == "nemotron" else None,
        "clip": str(args.clip),
        "clip_seconds": len(audio) / SAMPLE_RATE,
        "right_context_frames": args.right_context,
        "chunk_ms": args.chunk_ms,
        "finalize_target_ms": list(FINALIZE_TARGET_MS),
        "finalize": latency_stats(finalize),
        "streaming": {
            **streaming,
            "text": streams[0]["text"],
            "chunk_latency": streams[0]["chunk_latency"],
            "partial_updates": streams[0]["partial_updates"],
            "partials": streams[0]["partials"],
            "words": words_to_json(streams[0]["words"]),
        },
        "offline": {
            **evaluate(ref, offline["words"], whisper),
            "text": offline["text"],
            "decode_ms": offline["decode_ms"],
            "words": words_to_json(offline["words"]),
        },
        "gate_pass": streaming["score"]["gate_pass"] and streaming["timing_monotonic"],
    }


def parse_args(argv: Sequence[str] | None):
    parser = argparse.ArgumentParser(description="Parakeet filler recall and finalize latency")
    parser.add_argument("--clip", type=Path, default=CLIP)
    parser.add_argument("--engine", choices=sorted(MODEL_IDS), default="parakeet")
    parser.add_argument("--model")
    parser.add_argument("--delay-ms", type=int, default=320, help="nemotron: 80, 320, 560 or 1120")
    parser.add_argument("--whisper", type=Path, help="whisper.cpp -ojf JSON for the same clip")
    parser.add_argument("--right-context", type=int, default=16, help="encoder frames (80 ms)")
    parser.add_argument("--chunk-ms", type=int, default=160)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    args.model = args.model or MODEL_IDS[args.engine]
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    problem = preflight(args.clip, args.model)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    from voice_agent.ops.stamp import write_result

    audio = read_clip(args.clip)
    if args.engine == "nemotron":
        from mlx_audio.stt import load

        model = load(args.model)
        streams = [
            run_nemotron_streaming(model, args.clip, audio, args.delay_ms)
            for _ in range(args.repeats)
        ]
    else:
        from parakeet_mlx import from_pretrained

        model = from_pretrained(args.model)
        streams = [
            run_streaming(model, audio, args.right_context, args.chunk_ms)
            for _ in range(args.repeats)
        ]
    payload = build_payload(args, audio, streams, run_offline(model, args.clip, args.engine))
    path = write_result("filler", payload)
    print(f"wrote {path}")
    print(f"um/uh recall: {payload['streaming']['score']['um_uh']['recall']}")
    print(f"finalize p50 ms: {payload['finalize'].get('p50_ms')}")
    print(f"gate_pass: {payload['gate_pass']}")
    return 0 if payload["gate_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

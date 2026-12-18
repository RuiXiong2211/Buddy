import argparse
import json
import os
import re
import subprocess
import threading
import time
import wave
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from bench.llm_common import GB, WORK_DIR, SileroVad, summarize, vm_counters
from bench.meralion_worker import ASR_CONTENT, GENERATION, REPO, REVISION
from voice_agent.ops.stamp import RESULTS_DIR, write_result

SAMPLE_RATE = 16000
WINDOW = 512
WINDOW_S = WINDOW / SAMPLE_RATE
FIXTURES = RESULTS_DIR.parent / "fixtures" / "podcast"
VENV_PYTHON = RESULTS_DIR.parent / "envs" / "meralion" / "bin" / "python"
WORKER = RESULTS_DIR.parent / "meralion_worker.py"
MER_DIR = WORK_DIR / "meralion"
PARAKEET_ID = "mlx-community/parakeet-tdt-0.6b-v2"
PARAKEET_CHUNK_S = 120.0
PARAKEET_OVERLAP_S = 15.0
WAVS = {
    "3min": FIXTURES / "excerpt-3min.wav",
    "10min": FIXTURES / "excerpt-10min.wav",
    "full": FIXTURES / "full.wav",
    "10min-opus": FIXTURES / "excerpt-10min-opus.wav",
}
CHUNK_SOURCE = {"10min-opus": "10min"}
MAX_CHUNK_S = 30.0
MIN_TAIL_S = 10.0
MIN_CUT_S = 5.0
SPEECH_THRESHOLD = 0.5
MIN_PAUSE_TIERS_S = (0.3, 0.1)
HARD_CUT = "quietest_window"
MIN_AVAILABLE_GB = 4.0
MAX_SWAPOUT_BYTES = 2**30
MIN_REAL_TIME_FACTOR = 2.0
SINGLISH = ("lah", "lor", "leh", "sia", "meh", "hor", "can", "shiok", "alamak", "walao", "wah")
NUMBER_WORDS = frozenset(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty "
    "ninety hundred thousand million billion first second third fourth fifth".split()
)
FILLERS = frozenset(("uh", "um", "er", "erm", "hmm", "mm"))
LOOP_MIN_REPEATS = 4
LOOP_MAX_N = 8
VOICED_EMPTY_MIN_S = 1.0
STATE: dict[str, Any] = {}


def normalize_words(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = re.sub(r"[-–—_/]", " ", text)
    text = re.sub(r"['’]", "", text)
    text = re.sub(r"[^\w\s]", "", text)
    return text.split()


def align(ref: Sequence[str], hyp: Sequence[str]) -> list[tuple[str, str | None, str | None]]:
    n, m = len(ref), len(hyp)
    cost = np.zeros((n + 1, m + 1), dtype=np.int32)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            diag = cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1])
            cost[i, j] = min(diag, cost[i - 1, j] + 1, cost[i, j - 1] + 1)
    ops: list[tuple[str, str | None, str | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and cost[i, j] == cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            kind = "eq" if ref[i - 1] == hyp[j - 1] else "sub"
            ops.append((kind, ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and cost[i, j] == cost[i - 1, j] + 1:
            ops.append(("del", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def word_error_rate(ref: Sequence[str], hyp: Sequence[str]) -> dict[str, Any]:
    ops = align(ref, hyp)
    counts = Counter(kind for kind, _, _ in ops)
    errors = counts["sub"] + counts["del"] + counts["ins"]
    return {
        "wer": errors / len(ref) if ref else float("nan"),
        "ref_words": len(ref),
        "hyp_words": len(hyp),
        "substitutions": counts["sub"],
        "deletions": counts["del"],
        "insertions": counts["ins"],
    }


def diff_spans(ops: Sequence[tuple[str, str | None, str | None]]) -> list[tuple[str, str]]:
    spans: list[tuple[str, str]] = []
    ref_run: list[str] = []
    hyp_run: list[str] = []
    for kind, ref_word, hyp_word in [*ops, ("eq", None, None)]:
        if kind != "eq":
            if ref_word is not None:
                ref_run.append(ref_word)
            if hyp_word is not None:
                hyp_run.append(hyp_word)
            continue
        if ref_run or hyp_run:
            spans.append((" ".join(ref_run), " ".join(hyp_run)))
        ref_run, hyp_run = [], []
    return spans


def top_spans(
    ops: Sequence[tuple[str, str | None, str | None]], limit: int = 30
) -> list[dict[str, Any]]:
    counts = Counter(diff_spans(ops))
    return [
        {"reference": ref or "(none)", "hypothesis": hyp or "(none)", "count": count}
        for (ref, hyp), count in counts.most_common(limit)
    ]


def count_tokens(words: Sequence[str], vocabulary: Sequence[str]) -> dict[str, int]:
    counts = Counter(words)
    return {word: counts[word] for word in vocabulary}


def is_digit_token(word: str) -> bool:
    return any(char.isdigit() for char in word)


def number_style_stats(words: Sequence[str]) -> dict[str, int]:
    return {
        "digit_tokens": sum(is_digit_token(w) for w in words),
        "number_word_tokens": sum(w in NUMBER_WORDS for w in words),
    }


def digit_word_differences(
    ops: Sequence[tuple[str, str | None, str | None]],
) -> dict[str, Any]:
    pairs: Counter[tuple[str, str]] = Counter()
    for ref_span, hyp_span in diff_spans(ops):
        ref_words, hyp_words = ref_span.split(), hyp_span.split()
        ref_digits = any(is_digit_token(w) for w in ref_words)
        hyp_digits = any(is_digit_token(w) for w in hyp_words)
        ref_names = any(w in NUMBER_WORDS for w in ref_words)
        hyp_names = any(w in NUMBER_WORDS for w in hyp_words)
        if (ref_digits and hyp_names) or (ref_names and hyp_digits):
            pairs[(ref_span, hyp_span)] += 1
    return {
        "total": sum(pairs.values()),
        "pairs": [
            {"reference": r, "hypothesis": h, "count": c} for (r, h), c in pairs.most_common(15)
        ],
    }


def longest_repeat(words: Sequence[str], max_n: int = LOOP_MAX_N) -> dict[str, Any]:
    best = {"n": 0, "repeats": 1, "ngram": ""}
    for n in range(1, max_n + 1):
        for start in range(len(words) - n + 1):
            gram = words[start : start + n]
            repeats = 1
            pos = start + n
            while words[pos : pos + n] == gram:
                repeats += 1
                pos += n
            if repeats > best["repeats"]:
                best = {"n": n, "repeats": repeats, "ngram": " ".join(gram)}
    return best


def split_pauses(probs: np.ndarray, threshold: float, min_pause_s: float) -> list[float]:
    quiet = probs < threshold
    cuts: list[float] = []
    start: int | None = None
    for i, flag in enumerate([*quiet, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            if (i - start) * WINDOW_S >= min_pause_s:
                cuts.append((start + i) / 2 * WINDOW_S)
            start = None
    return cuts


def quietest_in(probs: np.ndarray, lo_s: float, hi_s: float) -> float:
    lo = max(0, int(lo_s / WINDOW_S))
    hi = min(len(probs), max(lo + 1, int(hi_s / WINDOW_S)))
    return (lo + int(np.argmin(probs[lo:hi])) + 0.5) * WINDOW_S


def choose_cut(
    probs: np.ndarray, tiers: Sequence[Sequence[float]], lo_s: float, hi_s: float
) -> tuple[float, str] | None:
    for pauses, min_pause in zip(tiers, MIN_PAUSE_TIERS_S, strict=True):
        inside = [p for p in pauses if lo_s < p <= hi_s]
        if inside:
            return max(inside), f"pause_{min_pause}s"
    return None


def nearest_cut(
    tiers: Sequence[Sequence[float]], lo_s: float, hi_s: float, target_s: float
) -> tuple[float, str] | None:
    for pauses, min_pause in zip(tiers, MIN_PAUSE_TIERS_S, strict=True):
        inside = [p for p in pauses if lo_s <= p <= hi_s]
        if inside:
            return min(inside, key=lambda p: abs(p - target_s)), f"pause_{min_pause}s"
    return None


def plan_chunks(
    probs: np.ndarray, total_s: float, *, max_s: float = MAX_CHUNK_S, min_tail_s: float = MIN_TAIL_S
) -> tuple[list[tuple[float, float]], dict[str, int]]:
    tiers = [split_pauses(probs, SPEECH_THRESHOLD, m) for m in MIN_PAUSE_TIERS_S]
    cuts: Counter[str] = Counter()
    bounds: list[tuple[float, float]] = []
    start = 0.0
    while total_s - start > max_s:
        picked = choose_cut(probs, tiers, start + MIN_CUT_S, start + max_s)
        if picked is None:
            picked = (quietest_in(probs, start + max_s - MIN_CUT_S, start + max_s), HARD_CUT)
        cuts[picked[1]] += 1
        bounds.append((start, picked[0]))
        start = picked[0]
    bounds.append((start, total_s))
    if len(bounds) < 2 or bounds[-1][1] - bounds[-1][0] >= min_tail_s:
        return bounds, dict(cuts)
    prev_start = bounds[-2][0]
    if total_s - prev_start <= max_s:
        return [*bounds[:-2], (prev_start, total_s)], dict(cuts)
    mid = (prev_start + total_s) / 2
    lo, hi = total_s - max_s, prev_start + max_s
    picked = nearest_cut(tiers, lo, hi, mid)
    if picked is None:
        picked = (quietest_in(probs, max(lo, mid - 1.0), min(hi, mid + 1.0)), HARD_CUT)
    cuts[picked[1]] += 1
    return [*bounds[:-2], (prev_start, picked[0]), (picked[0], total_s)], dict(cuts)


def voiced_seconds(probs: np.ndarray, start_s: float, end_s: float) -> float:
    lo, hi = int(start_s / WINDOW_S), int(end_s / WINDOW_S)
    return float((probs[lo:hi] >= SPEECH_THRESHOLD).sum() * WINDOW_S)


def length_distribution(lengths: Sequence[float]) -> dict[str, Any]:
    bins = Counter(int(length // 5) * 5 for length in lengths)
    return {
        **summarize(lengths),
        "min": float(min(lengths)),
        "histogram_5s": {f"{b}-{b + 5}s": bins[b] for b in sorted(bins)},
    }


def real_time_factor(audio_s: float, wall_s: float) -> float:
    return audio_s / wall_s


def swapout_page_limit(page_size: int, limit_bytes: int = MAX_SWAPOUT_BYTES) -> int:
    return limit_bytes // page_size


def chunk_flags(
    text: str, chunk_s: float, voiced_s: float, tokens: int, max_tokens: int
) -> dict[str, Any]:
    words = normalize_words(text)
    repeat = longest_repeat(words)
    return {
        "words": len(words),
        "words_per_s": len(words) / chunk_s,
        "words_per_voiced_s": len(words) / voiced_s if voiced_s > 0 else None,
        "empty_for_voiced": not words and voiced_s >= VOICED_EMPTY_MIN_S,
        "repeat_loop": repeat["repeats"] >= LOOP_MIN_REPEATS,
        "longest_repeat": repeat,
        "hit_token_cap": tokens >= max_tokens,
    }


def format_clock(seconds: float) -> str:
    return f"{int(seconds // 60):02d}:{seconds % 60:05.2f}"


def read_wav_samples(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


class Watchdog:
    def __init__(self) -> None:
        self.page_size = int(
            subprocess.run(
                ["sysctl", "-n", "hw.pagesize"], capture_output=True, text=True, check=True
            ).stdout
        )
        self.max_swapout_pages = swapout_page_limit(self.page_size)
        self.child: subprocess.Popen | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.begin_window()

    def begin_window(self) -> None:
        self.base_swapouts = vm_counters()["swapouts"]
        self.available_min_gb = float("inf")

    def _run(self) -> None:
        import psutil

        ticks = 0
        while not self._stop.wait(0.25):
            ticks += 1
            available = psutil.virtual_memory().available / GB
            self.available_min_gb = min(self.available_min_gb, available)
            if available < MIN_AVAILABLE_GB:
                self.trip(f"available memory {available:.2f} GB under {MIN_AVAILABLE_GB} GB")
            if ticks % 4:
                continue
            delta = vm_counters()["swapouts"] - self.base_swapouts
            if delta > self.max_swapout_pages:
                self.trip(f"swapouts {delta} pages over {self.max_swapout_pages}")

    def stats(self) -> dict[str, Any]:
        delta = vm_counters()["swapouts"] - self.base_swapouts
        return {
            "swapouts_delta_pages": delta,
            "swapouts_delta_gb": delta * self.page_size / GB,
            "swapout_abort_pages": self.max_swapout_pages,
            "page_size": self.page_size,
            "available_min_gb": self.available_min_gb,
            "available_abort_gb": MIN_AVAILABLE_GB,
        }

    def trip(self, reason: str) -> None:
        import psutil

        if self.child is not None:
            self.child.kill()
        info = {
            "abort": reason,
            "state": STATE,
            "watchdog": self.stats(),
            "available_gb_at_trip": psutil.virtual_memory().available / GB,
        }
        path = write_result("meralion-aborted", info)
        print(f"ABORT: {reason}; wrote {path}", flush=True)
        os._exit(3)

    def __enter__(self) -> "Watchdog":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()


def vad_probs(path: Path) -> np.ndarray:
    audio = read_wav_samples(path)
    vad = SileroVad()
    count = len(audio) // WINDOW
    probs = np.empty(count, dtype=np.float32)
    for i in range(count):
        probs[i] = vad(audio[i * WINDOW : (i + 1) * WINDOW])
    return probs


def probs_path(name: str) -> Path:
    return MER_DIR / f"vad-{name}.npy"


def chunks_path(name: str) -> Path:
    return MER_DIR / f"chunks-{name}.json"


def worker_path(name: str, device: str) -> Path:
    return MER_DIR / f"worker-{name}-{device}.json"


def parakeet_path(name: str) -> Path:
    return MER_DIR / f"parakeet-{name}.json"


def stage_chunk(name: str) -> dict[str, Any]:
    wav = WAVS[name]
    began = time.perf_counter()
    probs = vad_probs(wav)
    vad_s = time.perf_counter() - began
    np.save(probs_path(name), probs)
    total_s = read_wav_samples(wav).shape[0] / SAMPLE_RATE
    bounds, cut_kinds = plan_chunks(probs, total_s)
    chunks = [
        {
            "idx": i,
            "start_s": start,
            "end_s": end,
            "voiced_s": voiced_seconds(probs, start, end),
        }
        for i, (start, end) in enumerate(bounds)
    ]
    payload = {
        "task": "chunking",
        "audio": name,
        "audio_s": total_s,
        "vad_wall_s": vad_s,
        "vad_x_real_time": real_time_factor(total_s, vad_s),
        "rule": {
            "max_chunk_s": MAX_CHUNK_S,
            "min_tail_s": MIN_TAIL_S,
            "speech_threshold": SPEECH_THRESHOLD,
            "pause_tiers_s": list(MIN_PAUSE_TIERS_S),
            "min_cut_from_start_s": MIN_CUT_S,
            "overlap": "none",
            "tail_over_30s_rule": "re-split previous chunk plus tail at the pause nearest "
            "their midpoint, so no chunk exceeds 30 s",
        },
        "chunk_count": len(chunks),
        "cuts_by_kind": cut_kinds,
        "length_s": length_distribution([c["end_s"] - c["start_s"] for c in chunks]),
        "chunks": chunks,
    }
    chunks_path(name).write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {write_result(f'meralion-chunking-{name}', payload)}", flush=True)
    return payload


def load_chunks(name: str) -> dict[str, Any]:
    return json.loads(chunks_path(CHUNK_SOURCE.get(name, name)).read_text())


def venv_info() -> dict[str, Any]:
    listing = subprocess.run(
        ["uv", "pip", "list", "--python", str(VENV_PYTHON), "--format", "json"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    size_kb = subprocess.run(
        ["du", "-sk", str(VENV_PYTHON.parents[1])], capture_output=True, text=True, check=True
    ).stdout.split()[0]
    return {
        "path": str(VENV_PYTHON.parents[1]),
        "disk_kb_du": int(size_kb),
        "packages": {p["name"]: p["version"] for p in json.loads(listing)},
    }


def run_worker(name: str, device: str, dtype: str, watchdog: Watchdog) -> dict[str, Any]:
    MER_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks(name)["chunks"]
    manifest = {"wav": str(WAVS[name]), "chunks": chunks}
    manifest_file = MER_DIR / f"manifest-{name}.json"
    manifest_file.write_text(json.dumps(manifest))
    output = worker_path(name, device)
    output.unlink(missing_ok=True)
    log = MER_DIR / f"worker-{name}-{device}.log"
    env = {**os.environ, "HF_HUB_OFFLINE": "1"}
    cmd = [str(VENV_PYTHON), "-I", str(WORKER), str(manifest_file), str(output)]
    cmd += ["--device", device, "--dtype", dtype]
    STATE.update(stage=f"mer-{name}", device=device)
    watchdog.begin_window()
    began = time.perf_counter()
    with log.open("w") as sink:
        proc = subprocess.Popen(cmd, stdout=sink, stderr=subprocess.STDOUT, env=env)
        watchdog.child = proc
        code = proc.wait()
    process_wall_s = time.perf_counter() - began
    watchdog.child = None
    if code != 0 or not output.exists():
        tail = log.read_text()[-3000:]
        raise SystemExit(f"worker failed (exit {code}); log {log}\n{tail}")
    result = json.loads(output.read_text())
    result["process_wall_s"] = process_wall_s
    result["watchdog"] = watchdog.stats()
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def speed_payload(name: str, result: dict[str, Any]) -> dict[str, Any]:
    rows = result["chunks"]
    wall = result["transcribe_wall_s"]
    audio_s = result["audio_s"]
    return {
        "task": "speed",
        "audio": name,
        "engine": "MERaLiON-3-3B-ASR",
        "repo": REPO,
        "revision": REVISION,
        "device": result["device"],
        "dtype": result["dtype"],
        "attn_implementation": result["attn_implementation"],
        "prompt_content": ASR_CONTENT,
        "prompt_rendered": result["prompt_rendered"],
        "generation": GENERATION,
        "generation_config_json": result["generation_config_json"],
        "audio_s": audio_s,
        "chunk_count": len(rows),
        "transcribe_wall_s": wall,
        "x_real_time": real_time_factor(audio_s, wall),
        "process_wall_s": result["process_wall_s"],
        "x_real_time_including_load": real_time_factor(audio_s, result["process_wall_s"]),
        "cold_first_chunk": result["cold_first_chunk"],
        "chunk_latency_s": summarize([r["wall_s"] for r in rows]),
        "tokens_total": sum(r["tokens"] for r in rows),
        "tokens_per_chunk": summarize([r["tokens"] for r in rows]),
        "tokens_per_s": sum(r["tokens"] for r in rows) / wall,
        "load": result["load"],
        "mps_driver_peak_gb": result["mps_driver_peak_gb"],
        "mps_current_peak_gb": result["mps_current_peak_gb"],
        "worker_rss_peak_gb": result["rss_peak_gb"],
        "venv_packages_seen_by_worker": result["venv_packages"],
        "watchdog": result["watchdog"],
    }


def stage_mer(name: str, device: str, dtype: str, watchdog: Watchdog) -> dict[str, Any]:
    result = run_worker(name, device, dtype, watchdog)
    payload = speed_payload(name, result)
    print(f"wrote {write_result(f'meralion-speed-{name}', payload)}", flush=True)
    print(f"{name}: {payload['x_real_time']:.2f}x real time", flush=True)
    return payload


def write_load_result(device: str) -> None:
    result = json.loads(worker_path("3min", device).read_text())
    payload = {
        "task": "load",
        "engine": "MERaLiON-3-3B-ASR",
        "revision": REVISION,
        "device": result["device"],
        "dtype": result["dtype"],
        "load": result["load"],
        "peak_mps_driver_gb_3min_run": result["mps_driver_peak_gb"],
        "peak_rss_gb_3min_run": result["rss_peak_gb"],
        "venv": venv_info(),
        "venv_note": "du -sk of the venv directory; uv installs may hardlink or clone from its "
        "cache, so physical extra disk can differ from this apparent size",
        "watchdog": result["watchdog"],
    }
    print(f"wrote {write_result('meralion-load', payload)}", flush=True)


def stage_parakeet(names: Sequence[str], watchdog: Watchdog) -> None:
    import mlx.core as mx
    import psutil
    from parakeet_mlx import from_pretrained

    STATE["stage"] = "parakeet-load"
    watchdog.begin_window()
    mx.reset_peak_memory()
    began = time.perf_counter()
    model = from_pretrained(PARAKEET_ID)
    load_s = time.perf_counter() - began
    load = {
        "load_s": load_s,
        "mx_active_gb": mx.get_active_memory() / GB,
        "rss_gb": psutil.Process().memory_info().rss / GB,
    }
    for name in names:
        STATE["stage"] = f"parakeet-{name}"
        watchdog.begin_window()
        mx.reset_peak_memory()
        began = time.perf_counter()
        result = model.transcribe(
            WAVS[name], chunk_duration=PARAKEET_CHUNK_S, overlap_duration=PARAKEET_OVERLAP_S
        )
        wall = time.perf_counter() - began
        audio_s = read_wav_samples(WAVS[name]).shape[0] / SAMPLE_RATE
        payload = {
            "task": "parakeet",
            "audio": name,
            "engine": "parakeet-tdt-0.6b-v2",
            "model": PARAKEET_ID,
            "fed_as": f"model.transcribe(wav_path, chunk_duration={PARAKEET_CHUNK_S}, "
            f"overlap_duration={PARAKEET_OVERLAP_S}); offline, greedy, bfloat16 default",
            "audio_s": audio_s,
            "wall_s": wall,
            "x_real_time": real_time_factor(audio_s, wall),
            "load": load,
            "mx_peak_gb": mx.get_peak_memory() / GB,
            "rss_gb": psutil.Process().memory_info().rss / GB,
            "watchdog": watchdog.stats(),
            "text": result.text,
            "sentences": [
                {"start_s": s.start, "end_s": s.end, "text": s.text} for s in result.sentences
            ],
        }
        parakeet_path(name).write_text(json.dumps(payload, indent=2) + "\n")
        summary = {k: v for k, v in payload.items() if k not in ("text", "sentences")}
        summary["word_count"] = len(normalize_words(result.text))
        print(f"wrote {write_result(f'meralion-parakeet-{name}', summary)}", flush=True)
        print(f"parakeet {name}: {payload['x_real_time']:.2f}x real time", flush=True)


def mer_text(result: dict[str, Any]) -> str:
    return " ".join(r["text"] for r in result["chunks"])


def drop_fillers(words: Sequence[str]) -> list[str]:
    return [w for w in words if w not in FILLERS]


def agreement(ref_text: str, hyp_text: str, *, skip_fillers: bool = False) -> dict[str, Any]:
    ref, hyp = normalize_words(ref_text), normalize_words(hyp_text)
    if skip_fillers:
        ref, hyp = drop_fillers(ref), drop_fillers(hyp)
    ops = align(ref, hyp)
    return {
        **word_error_rate(ref, hyp),
        "top_differing_spans": top_spans(ops, 30),
        "digit_vs_word_differences": digit_word_differences(ops),
    }


def engine_profile(text: str) -> dict[str, Any]:
    words = normalize_words(text)
    return {
        "words": len(words),
        "singlish_tokens": count_tokens(words, SINGLISH),
        "singlish_total": sum(count_tokens(words, SINGLISH).values()),
        "singlish_total_without_can": sum(
            v for k, v in count_tokens(words, SINGLISH).items() if k != "can"
        ),
        **number_style_stats(words),
    }


def hallucination_payload(name: str, device: str) -> dict[str, Any]:
    result = json.loads(worker_path(name, device).read_text())
    chunk_meta = {c["idx"]: c for c in load_chunks(name)["chunks"]}
    rows = []
    for row in result["chunks"]:
        length = row["end_s"] - row["start_s"]
        flags = chunk_flags(
            row["text"], length, chunk_meta[row["idx"]]["voiced_s"], row["tokens"], 512
        )
        rows.append({"idx": row["idx"], "start_s": row["start_s"], "chunk_s": length, **flags})
    wps = [r["words_per_s"] for r in rows]
    top = sorted(rows, key=lambda r: r["words_per_s"], reverse=True)[:5]
    return {
        "audio": name,
        "chunks": len(rows),
        "empty_for_voiced_audio": [r["idx"] for r in rows if r["empty_for_voiced"]],
        "empty_text_any": sum(r["words"] == 0 for r in rows),
        "repeat_loop_chunks": [
            {"idx": r["idx"], **r["longest_repeat"]} for r in rows if r["repeat_loop"]
        ],
        "hit_512_token_cap": [r["idx"] for r in rows if r["hit_token_cap"]],
        "words_per_s": {**summarize(wps), "min": float(min(wps))},
        "highest_words_per_s": [
            {"idx": r["idx"], "start_s": r["start_s"], "words_per_s": r["words_per_s"]} for r in top
        ],
        "thresholds": {
            "loop_min_repeats": LOOP_MIN_REPEATS,
            "loop_max_ngram": LOOP_MAX_N,
            "voiced_empty_min_s": VOICED_EMPTY_MIN_S,
        },
    }


def transcript_lines_mer(result: dict[str, Any]) -> list[str]:
    return [
        f"[{format_clock(r['start_s'])}-{format_clock(r['end_s'])}] {r['text']}"
        for r in result["chunks"]
    ]


def transcript_lines_parakeet(parakeet: dict[str, Any]) -> list[str]:
    return [
        f"[{format_clock(s['start_s'])}-{format_clock(s['end_s'])}] {s['text']}"
        for s in parakeet["sentences"]
    ]


def stage_analyze(device: str) -> None:
    stamp_ts = time.strftime("%Y%m%dT%H%M%S%z")
    mer = {
        n: json.loads(worker_path(n, device).read_text())
        for n in WAVS
        if worker_path(n, device).exists()
    }
    parakeet = {
        n: json.loads(parakeet_path(n).read_text())
        for n in ("3min", "10min")
        if parakeet_path(n).exists()
    }
    agree: dict[str, Any] = {
        "note": "agreement between two systems, not accuracy: no reference transcript exists",
        "normalization": "lowercase; commas inside numbers removed; hyphens, slashes and "
        "underscores to space; apostrophes and other punctuation removed; whitespace collapsed",
        "singlish_vocabulary": list(SINGLISH),
        "singlish_note": "'can' is also an ordinary English word, so the total is shown with "
        "and without it",
    }
    for name in ("3min", "10min"):
        if name not in mer or name not in parakeet:
            continue
        mer_text_value, pk_text = mer_text(mer[name]), parakeet[name]["text"]
        agree[name] = {
            "parakeet_hyp_vs_meralion_ref": agreement(mer_text_value, pk_text),
            "meralion_hyp_vs_parakeet_ref": agreement(pk_text, mer_text_value),
            "without_fillers": {
                "fillers_dropped": sorted(FILLERS),
                "parakeet_hyp_vs_meralion_ref": agreement(
                    mer_text_value, pk_text, skip_fillers=True
                ),
                "meralion_hyp_vs_parakeet_ref": agreement(
                    pk_text, mer_text_value, skip_fillers=True
                ),
            },
            "profile_meralion": engine_profile(mer_text_value),
            "profile_parakeet": engine_profile(pk_text),
        }
    print(f"wrote {write_result('meralion-agreement', agree)}", flush=True)
    if "10min" in mer and "10min-opus" in mer:
        lossless, opus = mer_text(mer["10min"]), mer_text(mer["10min-opus"])
        same = sum(
            normalize_words(a["text"]) == normalize_words(b["text"])
            for a, b in zip(mer["10min"]["chunks"], mer["10min-opus"]["chunks"], strict=True)
        )
        payload = {
            "note": "same chunk boundaries for both inputs; agreement, not accuracy",
            "opus_settings": "libopus voip 24k vbr mono, compression_level 10, 20 ms frames",
            "chunks": len(mer["10min"]["chunks"]),
            "chunks_with_identical_normalized_text": same,
            "opus_hyp_vs_lossless_ref": agreement(lossless, opus),
            "lossless_hyp_vs_opus_ref": agreement(opus, lossless),
            "x_real_time_lossless": mer["10min"]["audio_s"] / mer["10min"]["transcribe_wall_s"],
            "x_real_time_opus": mer["10min-opus"]["audio_s"]
            / mer["10min-opus"]["transcribe_wall_s"],
        }
        print(f"wrote {write_result('meralion-opus-vs-lossless', payload)}", flush=True)
    halluc = {n: hallucination_payload(n, device) for n in mer}
    print(f"wrote {write_result('meralion-hallucination', halluc)}", flush=True)
    if "10min" in mer:
        path = RESULTS_DIR / f"meralion-transcript-meralion-{stamp_ts}.txt"
        path.write_text("\n".join(transcript_lines_mer(mer["10min"])) + "\n")
        print(f"wrote {path}", flush=True)
    if "10min" in parakeet:
        path = RESULTS_DIR / f"meralion-transcript-parakeet-{stamp_ts}.txt"
        path.write_text("\n".join(transcript_lines_parakeet(parakeet["10min"])) + "\n")
        print(f"wrote {path}", flush=True)


def full_run_allowed(device: str) -> bool:
    path = worker_path("10min", device)
    if not path.exists():
        return False
    result = json.loads(path.read_text())
    return real_time_factor(result["audio_s"], result["transcribe_wall_s"]) >= MIN_REAL_TIME_FACTOR


def run_all(device: str, dtype: str) -> None:
    for name in ("3min", "10min", "full"):
        stage_chunk(name)
    with Watchdog() as watchdog:
        stage_mer("3min", device, dtype, watchdog)
        write_load_result(device)
        stage_mer("10min", device, dtype, watchdog)
        stage_mer("10min-opus", device, dtype, watchdog)
        if full_run_allowed(device):
            stage_mer("full", device, dtype, watchdog)
        else:
            skipped = {"skipped": "full run: 10 minute run was under 2x real time"}
            print(f"wrote {write_result('meralion-speed-full-skipped', skipped)}", flush=True)
        stage_parakeet(("3min", "10min"), watchdog)
    stage_analyze(device)


STAGES = ("chunk", "mer", "parakeet", "analyze", "all")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("names", nargs="*", choices=list(WAVS))
    parser.add_argument("--device", default="mps", choices=["mps", "cpu"])
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = parser.parse_args()
    MER_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "all":
        run_all(args.device, args.dtype)
    elif args.stage == "chunk":
        for name in args.names or ("3min", "10min", "full"):
            stage_chunk(name)
    elif args.stage == "mer":
        with Watchdog() as watchdog:
            for name in args.names:
                stage_mer(name, args.device, args.dtype, watchdog)
    elif args.stage == "parakeet":
        with Watchdog() as watchdog:
            stage_parakeet(args.names or ("3min", "10min"), watchdog)
    else:
        stage_analyze(args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

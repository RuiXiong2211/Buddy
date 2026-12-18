import argparse
import importlib.util
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from bench.filler_run import read_clip

SAMPLE_RATE = 16000
WINDOW = 512
FRAME_MS = 32
THRESHOLD = 0.5
TAIL_MS = 150
MERGE_GAP_MS = 300
PLAYBACK_PATH = Path(__file__).resolve().parent / "fixtures" / "echo-monologue.wav"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class Rule:
    name: str
    threshold_playing: float = THRESHOLD
    confirm_idle_ms: int = 100
    confirm_playing_ms: int = 100
    ignore_playback: bool = False


RULES = (
    Rule("none"),
    Rule("C", confirm_playing_ms=200),
    Rule("A@0.6", threshold_playing=0.6),
    Rule("A@0.7", threshold_playing=0.7),
    Rule("A@0.8", threshold_playing=0.8),
    Rule("A@0.9", threshold_playing=0.9),
    Rule("A+C@0.8", threshold_playing=0.8, confirm_playing_ms=200),
    Rule("B", ignore_playback=True),
)
PREFERENCE = ("C", "A@0.6", "A@0.7", "A@0.8", "A@0.9", "A+C@0.8", "B")


def frames_needed(ms: int) -> int:
    return -(-ms // FRAME_MS)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.concatenate([[0], mask.astype(np.int8), [0]])
    edges = np.diff(padded)
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(s), int(e - s)) for s, e in zip(starts, ends, strict=True)]


def count_runs(mask: np.ndarray, min_ms: int) -> int:
    need = frames_needed(min_ms)
    return sum(length >= need for _, length in runs(mask))


def speech_segments(probs: np.ndarray, merge_gap_ms: int = MERGE_GAP_MS) -> list[tuple[int, int]]:
    segments: list[tuple[int, int]] = []
    for start, length in runs(probs >= THRESHOLD):
        span = (start * FRAME_MS, (start + length) * FRAME_MS)
        if segments and span[0] - segments[-1][1] < merge_gap_ms:
            segments[-1] = (segments[-1][0], span[1])
            continue
        segments.append(span)
    return segments


def interval_mask(n_frames: int, intervals_ms: Sequence[tuple[float, float]]) -> np.ndarray:
    mask = np.zeros(n_frames, dtype=bool)
    for start, end in intervals_ms:
        first = max(0, int(start // FRAME_MS))
        last = min(n_frames, int(-(-end // FRAME_MS)))
        mask[first:last] = True
    return mask


def replay(probs: np.ndarray, playing: np.ndarray, ignored: np.ndarray, rule: Rule) -> list[int]:
    threshold = np.where(playing, rule.threshold_playing, THRESHOLD)
    voiced = (probs >= threshold) & ~ignored
    need = np.where(
        playing, frames_needed(rule.confirm_playing_ms), frames_needed(rule.confirm_idle_ms)
    )
    events: list[int] = []
    run = 0
    fired = False
    for t in range(len(probs)):
        if not voiced[t]:
            run, fired = 0, False
            continue
        run += 1
        if run >= need[t] and not fired:
            events.append(t)
            fired = True
    return events


def evaluate_rule(probs, playing, ignored, rule: Rule) -> dict:
    mask = ignored if rule.ignore_playback else np.zeros_like(ignored)
    events = replay(probs, playing, mask, rule)
    false_events = [t for t in events if playing[t]]
    blocked = float(mask[playing].mean()) if playing.any() and rule.ignore_playback else 0.0
    return {
        "rule": rule.name,
        "false_barge_ins": len(false_events),
        "first_false_ms": [t * FRAME_MS for t in false_events[:20]],
        "blocked_fraction": blocked,
    }


def recommend(results: Sequence[dict]) -> dict:
    by_name = {r["rule"]: r for r in results}
    for name in PREFERENCE:
        if by_name[name]["false_barge_ins"] == 0:
            return {
                "rule": name,
                "reason": "first rule in preference order with zero false barge-ins",
            }
    return {
        "rule": None,
        "reason": (
            "no rule reached zero false barge-ins; re-test, lower the volume, "
            "or rely on Headphones Mode"
        ),
    }


def analyze(
    rec_probs: np.ndarray, play_probs: np.ndarray, offset_ms: float, duration_ms: float
) -> dict:
    n = len(rec_probs)
    playing = interval_mask(n, [(offset_ms, offset_ms + duration_ms)])
    shifted = [(s + offset_ms, e + offset_ms + TAIL_MS) for s, e in speech_segments(play_probs)]
    ignored = interval_mask(n, shifted)
    voiced = rec_probs >= THRESHOLD
    results = [evaluate_rule(rec_probs, playing, ignored, rule) for rule in RULES]
    return {
        "recording_seconds": n * FRAME_MS / 1000,
        "covers_playback": n * FRAME_MS >= offset_ms + duration_ms,
        "playing_frames": int(playing.sum()),
        "voiced_runs_during_playback": {
            "ge_200ms": count_runs(voiced & playing, 200),
            "ge_100ms": count_runs(voiced & playing, 100),
        },
        "voiced_runs_outside_playback": {
            "ge_200ms": count_runs(voiced & ~playing, 200),
            "ge_100ms": count_runs(voiced & ~playing, 100),
        },
        "rules": results,
        "recommendation": recommend(results),
    }


def silero_probs(audio: np.ndarray) -> np.ndarray:
    import onnxruntime

    spec = importlib.util.find_spec("silero_vad")
    assert spec is not None and spec.submodule_search_locations
    model_path = Path(spec.submodule_search_locations[0]) / "data" / "silero_vad.onnx"
    options = onnxruntime.SessionOptions()
    options.inter_op_num_threads = options.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    padded = np.pad(audio, (0, -len(audio) % WINDOW)).astype(np.float32)
    state = np.zeros((2, 1, 128), dtype=np.float32)
    context = np.zeros((1, 64), dtype=np.float32)
    rate = np.array(SAMPLE_RATE, dtype=np.int64)
    probs = []
    for i in range(0, len(padded), WINDOW):
        x = np.concatenate([context, padded[None, i : i + WINDOW]], axis=1)
        out, state = session.run(None, {"input": x, "state": state, "sr": rate})
        context = x[:, -64:]
        probs.append(float(np.asarray(out).item()))
    return np.array(probs, dtype=np.float32)


def parse_args(argv: Sequence[str] | None):
    parser = argparse.ArgumentParser(description="Replay echo-guard rules on an echo recording")
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--meta", type=Path, help="defaults to the recording's .json sidecar")
    parser.add_argument("--playback", type=Path, default=PLAYBACK_PATH)
    return parser.parse_args(argv)


def missing_inputs(recording: Path, meta: Path, playback: Path) -> str | None:
    for label, path in (("recording", recording), ("meta", meta), ("playback", playback)):
        if not path.is_file():
            return f"Missing {label} file: {path}"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    meta_path = args.meta or args.recording.with_suffix(".json")
    problem = missing_inputs(args.recording, meta_path, args.playback)
    if problem:
        print(problem, file=sys.stderr)
        return 2
    from voice_agent.ops.stamp import write_result

    meta = json.loads(meta_path.read_text())
    result = analyze(
        silero_probs(read_clip(args.recording)),
        silero_probs(read_clip(args.playback)),
        meta["playback_offset_ms"],
        meta["playback_duration_ms"],
    )
    path = write_result("echo", {"recording": str(args.recording), "meta": meta, **result})
    print(f"wrote {path}")
    for rule in result["rules"]:
        print(f"{rule['rule']:>8}: {rule['false_barge_ins']} false barge-ins")
    print(f"recommendation: {result['recommendation']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

import time
from pathlib import Path

import numpy as np
import pytest

from bench.p1_transport import load_wav_16k_pcm
from voice_agent.models.silero_vad import VAD_WINDOW_BYTES, SileroVAD

pytestmark = pytest.mark.hardware

CLIP = Path(__file__).resolve().parents[2] / "bench" / "fixtures" / "own-speech-65s.wav"


def test_silero_vad_real_smoke():
    began_load = time.perf_counter()
    vad = SileroVAD()
    load_ms = (time.perf_counter() - began_load) * 1000.0

    pcm = load_wav_16k_pcm(CLIP, max_seconds=5.0)
    times_ms: list[float] = []
    probs: list[float] = []
    for off in range(0, len(pcm) - VAD_WINDOW_BYTES + 1, VAD_WINDOW_BYTES):
        t0 = time.perf_counter()
        probs.append(vad.speech_probability(pcm[off : off + VAD_WINDOW_BYTES]))
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    vad.reset()
    silence_prob = vad.speech_probability(b"\x00" * VAD_WINDOW_BYTES)

    arr = np.asarray(times_ms, dtype=np.float64)
    voiced_frac = sum(p >= 0.5 for p in probs) / max(1, len(probs))
    print(
        f"silero_vad: load_ms={load_ms:.1f} windows={len(probs)} "
        f"p50_ms={np.percentile(arr, 50):.3f} p95_ms={np.percentile(arr, 95):.3f} "
        f"max_ms={arr.max():.3f} voiced_frac={voiced_frac:.2f} silence_prob={silence_prob:.4f}"
    )
    assert voiced_frac > 0.2
    assert silence_prob < 0.5

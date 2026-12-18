import time
from pathlib import Path

import psutil
import pytest

from bench.llm_common import GB, mx_memory
from bench.p1_transport import load_wav_16k_pcm
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.nemotron_stt import NemotronStreamingSTT
from voice_agent.models.silero_vad import VAD_WINDOW_BYTES

pytestmark = pytest.mark.hardware

CLIP = Path(__file__).resolve().parents[2] / "bench" / "fixtures" / "own-speech-65s.wav"


async def test_nemotron_streaming_stt_real_smoke():
    import mlx.core as mx

    mx.reset_peak_memory()
    pcm = load_wav_16k_pcm(CLIP, max_seconds=6.0)
    with GpuWorker() as worker:
        t0 = time.perf_counter()
        stt = await NemotronStreamingSTT.create(worker)
        load_s = time.perf_counter() - t0

        base_ms = 10000
        t_feed = time.perf_counter()
        partial_updates = 0
        last_text = ""
        for idx, off in enumerate(range(0, len(pcm) - VAD_WINDOW_BYTES + 1, VAD_WINDOW_BYTES)):
            partial = await stt.feed(pcm[off : off + VAD_WINDOW_BYTES], base_ms + idx * 32)
            if partial.text != last_text:
                partial_updates += 1
                last_text = partial.text
        feed_s = time.perf_counter() - t_feed

        t_fin = time.perf_counter()
        final = await stt.finalize()
        finalize_ms = (time.perf_counter() - t_fin) * 1000.0

        await stt.reset()
        empty = await stt.finalize()

    mem = mx_memory()
    rss_gb = psutil.Process().memory_info().rss / GB
    print(
        f"nemotron_stt: load_s={load_s:.2f} feed_s={feed_s:.3f} finalize_ms={finalize_ms:.1f} "
        f"updates={partial_updates} words={len(final.word_timings)} "
        f"mx_active_gb={mem['mx_active_gb']:.2f} mx_peak_gb={mem['mx_peak_gb']:.2f} "
        f"rss_gb={rss_gb:.2f} text={final.text!r}"
    )
    assert final.text.strip()
    assert len(final.word_timings) > 0
    assert empty.text == ""
    for i, w in enumerate(final.word_timings):
        assert w.s_ms >= base_ms
        assert w.e_ms >= w.s_ms
        if i > 0:
            prev = final.word_timings[i - 1]
            assert w.s_ms >= prev.s_ms
            assert w.e_ms >= prev.e_ms

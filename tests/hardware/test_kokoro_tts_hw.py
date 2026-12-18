import asyncio
import time

import psutil
import pytest

from bench.llm_common import GB, mx_memory
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.kokoro_tts import KokoroTTS

pytestmark = pytest.mark.hardware


async def test_kokoro_tts_real_smoke():
    import mlx.core as mx

    mx.reset_peak_memory()
    with GpuWorker() as worker:
        t0 = time.perf_counter()
        tts = await KokoroTTS.create(worker)
        load_s = time.perf_counter() - t0

        async for _ in tts.synthesize("Warm up sentence.", cancel_event=asyncio.Event()):
            pass

        clause = "Sure, let's start with the requirements."
        t_synth = time.perf_counter()
        first_ms: float | None = None
        total_bytes = 0
        chunks = 0
        async for chunk in tts.synthesize(clause, cancel_event=asyncio.Event()):
            if first_ms is None:
                first_ms = (time.perf_counter() - t_synth) * 1000.0
            total_bytes += len(chunk)
            chunks += 1
        total_ms = (time.perf_counter() - t_synth) * 1000.0

        cancel = asyncio.Event()
        cancelled_chunks = 0
        async for _ in tts.synthesize(
            "First clause here. Second clause here.", cancel_event=cancel
        ):
            cancelled_chunks += 1
            cancel.set()

    audio_ms = (total_bytes * 1000) / (24000 * 2)
    mem = mx_memory()
    rss_gb = psutil.Process().memory_info().rss / GB
    print(
        f"kokoro_tts: load_s={load_s:.2f} first_chunk_ms={first_ms:.1f} total_ms={total_ms:.1f} "
        f"audio_ms={audio_ms:.0f} chunks={chunks} cancelled_chunks={cancelled_chunks} "
        f"mx_active_gb={mem['mx_active_gb']:.2f} mx_peak_gb={mem['mx_peak_gb']:.2f} "
        f"rss_gb={rss_gb:.2f}"
    )
    assert first_ms is not None
    assert total_bytes > 0
    assert total_bytes % 2 == 0
    assert cancelled_chunks == 1

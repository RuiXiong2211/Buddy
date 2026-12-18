import time
from pathlib import Path

import psutil
import pytest

from bench.llm_common import GB, mx_memory
from bench.p1_transport import load_wav_16k_pcm
from voice_agent.config import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.qwen_asr import QwenFinalSTT

pytestmark = pytest.mark.hardware

CLIP = Path(__file__).resolve().parents[2] / "bench" / "fixtures" / "own-speech-65s.wav"


async def test_qwen_asr_real_smoke():
    import mlx.core as mx

    mx.reset_peak_memory()
    pcm = load_wav_16k_pcm(CLIP, max_seconds=6.0)
    hotwords = load_modes()["system_design"].hotwords
    with GpuWorker() as worker:
        t0 = time.perf_counter()
        stt = await QwenFinalSTT.create(worker)
        load_s = time.perf_counter() - t0

        await stt.transcribe(pcm[: 16000 * 2], hotwords=hotwords)
        t_dec = time.perf_counter()
        text = await stt.transcribe(pcm, hotwords=hotwords)
        decode_ms = (time.perf_counter() - t_dec) * 1000.0

    mem = mx_memory()
    rss_gb = psutil.Process().memory_info().rss / GB
    print(
        f"qwen_asr: load_s={load_s:.2f} decode_6s_ms={decode_ms:.1f} "
        f"mx_active_gb={mem['mx_active_gb']:.2f} mx_peak_gb={mem['mx_peak_gb']:.2f} "
        f"rss_gb={rss_gb:.2f} text={text!r}"
    )
    assert text.strip()

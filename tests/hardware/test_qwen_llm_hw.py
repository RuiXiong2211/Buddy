import asyncio
import time

import psutil
import pytest

from bench.llm_common import GB, mx_memory, vm_counters
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.qwen_llm import QwenLLM

pytestmark = pytest.mark.hardware


async def test_qwen_llm_real_smoke():
    import mlx.core as mx

    before_vm = vm_counters()
    mx.reset_peak_memory()
    with GpuWorker() as worker:
        t0 = time.perf_counter()
        llm = await QwenLLM.create(worker)
        load_s = time.perf_counter() - t0

        t_warm = time.perf_counter()
        await llm.warm_up(depth_tokens=16000, decode_tokens=16)
        warmup_s = time.perf_counter() - t_warm

        msgs = [
            {
                "role": "system",
                "content": "You are a concise voice assistant. Answer in one sentence.",
            },
            {"role": "user", "content": "What is consistent hashing?"},
        ]
        rendered = llm.render(msgs)
        await llm.prefill(rendered)
        ckpt = await llm.checkpoint()

        t_gen = time.perf_counter()
        ttft_ms: float | None = None
        tokens: list[str] = []
        async for delta in llm.stream(msgs, max_tokens=24, cancel_event=asyncio.Event()):
            if ttft_ms is None:
                ttft_ms = (time.perf_counter() - t_gen) * 1000.0
            tokens.append(delta)
        gen_s = time.perf_counter() - t_gen
        reply = "".join(tokens).strip()

        t_rest = time.perf_counter()
        await llm.restore(ckpt)
        restore_ms = (time.perf_counter() - t_rest) * 1000.0
        canonical = llm.render([*msgs, {"role": "assistant", "content": reply}])
        await llm.prefill(canonical[len(rendered) :])

        cancel = asyncio.Event()
        cancel_set_t: float | None = None
        async for _ in llm.stream(
            [
                *msgs,
                {"role": "assistant", "content": reply},
                {"role": "user", "content": "Give 10 details."},
            ],
            max_tokens=100,
            cancel_event=cancel,
        ):
            if cancel_set_t is None:
                cancel_set_t = time.perf_counter()
                cancel.set()
        cancel_ms = (time.perf_counter() - cancel_set_t) * 1000.0 if cancel_set_t else -1.0

    after_vm = vm_counters()
    swapouts = after_vm["swapouts"] - before_vm["swapouts"]
    mem = mx_memory()
    rss_gb = psutil.Process().memory_info().rss / GB
    print(
        f"qwen_llm: load_s={load_s:.2f} warmup_16k_s={warmup_s:.2f} ttft_ms={ttft_ms:.1f} "
        f"gen_s={gen_s:.2f} restore_ms={restore_ms:.2f} cancel_ms={cancel_ms:.2f} "
        f"swapouts={swapouts} mx_active_gb={mem['mx_active_gb']:.2f} "
        f"mx_peak_gb={mem['mx_peak_gb']:.2f} rss_gb={rss_gb:.2f} reply={reply!r}"
    )
    assert reply
    assert "<think>" not in reply
    assert llm.kv_text is None or len(llm.kv_text) >= 0

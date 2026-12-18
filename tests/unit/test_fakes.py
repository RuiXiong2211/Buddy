import asyncio
import threading

import pytest

from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.fakes import (
    FakeFinalSTT,
    FakeLLM,
    FakeStreamingSTT,
    FakeTTS,
    FakeVAD,
)

pytestmark = pytest.mark.unit


def test_fake_vad_returns_scripted_probabilities():
    vad = FakeVAD([0.1, 0.8], default_prob=0.2)
    win = b"\x00" * 1024
    assert vad.speech_probability(win) == 0.1
    assert vad.speech_probability(win) == 0.8
    assert vad.speech_probability(win) == 0.2
    vad.reset()
    assert vad.reset_count == 1


async def test_fake_streaming_and_final_stt_run_on_gpu_worker():
    with GpuWorker() as worker:
        streaming = FakeStreamingSTT(worker, words=("kafka", "sharding"))
        p1 = await streaming.feed(b"\x00" * 640, 100)
        p2 = await streaming.feed(b"\x00" * 640, 120)
        final_stream = await streaming.finalize()
        assert p1.text == "kafka"
        assert p2.text == "kafka sharding"
        assert final_stream.word_timings[0].e_ms <= final_stream.word_timings[1].s_ms
        await streaming.reset()
        assert (await streaming.finalize()).text == ""

        final_stt = FakeFinalSTT(worker, transcripts=("Kafka sharding",))
        text = await final_stt.transcribe(b"\x00" * 640, hotwords=("Kafka",))
        assert text == "Kafka sharding"
        assert final_stt.calls == [(b"\x00" * 640, ("Kafka",))]


async def test_fake_llm_supports_cancel_checkpoint_restore_and_prefill():
    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("one two three four",), token_delay_s=0.01)
        ckpt = await llm.checkpoint()
        cancel = asyncio.Event()
        collected: list[str] = []
        async for tok in llm.stream(
            [{"role": "user", "content": "hi"}], max_tokens=10, cancel_event=cancel
        ):
            collected.append(tok)
            if len(collected) == 2:
                cancel.set()
        assert "".join(collected) == "one two"
        assert llm.kv_state == ["one", " two"]

        await llm.restore(ckpt)
        assert llm.kv_state == []
        await llm.prefill("one")
        assert llm.kv_state == ["one"]

        cancel_prefill = asyncio.Event()
        llm.prefill_delay_s = 0.2
        prefill_task = asyncio.create_task(llm.prefill("cancelled", cancel_event=cancel_prefill))
        await asyncio.sleep(0.01)
        cancel_prefill.set()
        await asyncio.wait_for(prefill_task, timeout=0.5)
        assert llm.kv_state == ["one"]


async def test_fake_tts_respects_cancel_between_synthesis_calls():
    with GpuWorker() as worker:
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=3, chunk_delay_s=0.005)
        cancel = asyncio.Event()
        chunks: list[bytes] = []
        async for chunk in tts.synthesize("one two", cancel_event=cancel):
            chunks.append(chunk)
            if len(chunks) == 2:
                cancel.set()
        assert len(chunks) == 2
        assert len(chunks[0]) == 960


async def test_fakes_inject_failures():
    with GpuWorker() as worker:
        stt = FakeFinalSTT(worker, fail_with=RuntimeError("stt down"))
        with pytest.raises(RuntimeError, match="stt down"):
            await stt.transcribe(b"\x00\x00")

        llm = FakeLLM(worker, fail_with=RuntimeError("llm down"))
        with pytest.raises(RuntimeError, match="llm down"):
            async for _ in llm.stream([], max_tokens=5, cancel_event=asyncio.Event()):
                pass

        tts = FakeTTS(worker, fail_with=RuntimeError("tts down"))
        with pytest.raises(RuntimeError, match="tts down"):
            async for _ in tts.synthesize("hi", cancel_event=asyncio.Event()):
                pass


def test_fake_vad_rejects_non_512_sample_windows():
    vad = FakeVAD([0.9])
    with pytest.raises(ValueError, match="512"):
        vad.speech_probability(b"\x00" * 640)
    with pytest.raises(ValueError, match="512"):
        vad.speech_probability(b"\x00" * 2)


async def test_gpu_worker_runs_stt_before_queued_prefill_without_preempting():
    with GpuWorker() as worker:
        order: list[str] = []
        gate_started = threading.Event()
        release_gate = threading.Event()

        def hold_worker() -> None:
            order.append("running_start")
            gate_started.set()
            release_gate.wait(timeout=2.0)
            order.append("running_end")

        stt = FakeStreamingSTT(worker, words=("hi",))
        llm = FakeLLM(worker)

        orig_feed = stt._feed_sync
        orig_prefill = llm._prefill_sync

        def tracked_feed(pcm: bytes, session_ms: int):
            order.append("stt")
            return orig_feed(pcm, session_ms)

        def tracked_prefill(text: str, cancel_event: asyncio.Event | None):
            order.append("prefill")
            return orig_prefill(text, cancel_event)

        stt._feed_sync = tracked_feed  # type: ignore[method-assign]
        llm._prefill_sync = tracked_prefill  # type: ignore[method-assign]

        blocker = asyncio.create_task(worker.run(hold_worker))
        assert await asyncio.to_thread(gate_started.wait, 2.0)

        prefill_task = asyncio.create_task(llm.prefill("old assistant text"))
        stt_task = asyncio.create_task(stt.feed(b"\x00" * 1024, 100))
        await asyncio.sleep(0)

        release_gate.set()
        await asyncio.gather(blocker, prefill_task, stt_task)

    assert order == ["running_start", "running_end", "stt", "prefill"]

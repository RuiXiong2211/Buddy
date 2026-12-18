import asyncio

import pytest

from voice_agent.config.modes import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.fakes import FakeFinalSTT, FakeLLM, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.session.controller import TurnController, WatchdogConfig
from voice_agent.session.pacer import AudioPacer, should_pace_tts


@pytest.mark.unit
async def test_audio_pacer_first_chunk_immediate_and_later_chunks_paced() -> None:
    now = [10.0]
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)
        now[0] += delay

    pacer = AudioPacer(
        clock=lambda: now[0],
        enabled=True,
        max_rate=2.0,
        lead_s=0.5,
        max_ahead_s=3.0,
        sleep_fn=fake_sleep,
    )
    cancel = asyncio.Event()

    assert await pacer.wait_for_send(0, cancel) is True
    assert sleeps == []

    assert await pacer.wait_for_send(400, cancel) is True
    assert sleeps == []

    assert await pacer.wait_for_send(1500, cancel) is True
    assert sleeps == [pytest.approx(0.5)]
    assert now[0] == pytest.approx(10.5)

    assert await pacer.wait_for_send(6500, cancel) is True
    assert now[0] == pytest.approx(13.5)


@pytest.mark.unit
async def test_audio_pacer_cancel_stops_wait_immediately() -> None:
    now = [0.0]
    pacer = AudioPacer(
        clock=lambda: now[0],
        enabled=True,
        max_rate=2.0,
        lead_s=0.0,
        max_ahead_s=1.0,
    )
    cancel = asyncio.Event()
    assert await pacer.wait_for_send(0, cancel) is True

    task = asyncio.create_task(pacer.wait_for_send(5000, cancel))
    await asyncio.sleep(0.02)
    assert not task.done()
    cancel.set()
    result = await asyncio.wait_for(task, timeout=0.5)
    assert result is False


@pytest.mark.unit
async def test_audio_pacer_disabled_flag_never_waits() -> None:
    now = [0.0]
    sleeps: list[float] = []

    async def fake_sleep(delay: float) -> None:
        sleeps.append(delay)

    pacer = AudioPacer(clock=lambda: now[0], enabled=False, sleep_fn=fake_sleep)
    cancel = asyncio.Event()
    assert await pacer.wait_for_send(0, cancel) is True
    assert await pacer.wait_for_send(10_000, cancel) is True
    assert sleeps == []


@pytest.mark.unit
async def test_audio_pacer_note_ack_reduces_buffer_wait() -> None:
    now = [0.0]
    pacer = AudioPacer(
        clock=lambda: now[0],
        enabled=True,
        max_rate=10.0,
        lead_s=0.0,
        max_ahead_s=2.0,
    )
    cancel = asyncio.Event()
    assert await pacer.wait_for_send(0, cancel) is True
    now[0] = 0.5
    assert pacer.compute_delay_s(4000) == pytest.approx(1.5)
    pacer.note_ack(2500)
    assert pacer.compute_delay_s(4000) == pytest.approx(0.0)


@pytest.mark.unit
def test_should_pace_tts_defaults_and_override() -> None:
    class KokoroTTS:
        pass

    with GpuWorker() as worker:
        fake_tts = FakeTTS(worker)
        real_tts = KokoroTTS()
        assert should_pace_tts(fake_tts, None) is False
        assert should_pace_tts(fake_tts, True) is True
        assert should_pace_tts(fake_tts, False) is False
        assert should_pace_tts(real_tts, None) is True
        assert should_pace_tts(real_tts, False) is False


@pytest.mark.unit
async def test_turn_controller_pacing_enabled_paces_and_cancels_cleanly() -> None:
    modes = load_modes()
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=[
                "One two three four five six seven eight nine ten eleven twelve thirteen fourteen."
            ],
        )
        tts = FakeTTS(worker, chunk_ms=40, chunks_per_word=4, chunk_delay_s=0.0)
        ctrl = TurnController(
            mode=modes["system_design"],
            vad=FakeVAD([0.05] * 20),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            watchdogs=WatchdogConfig(pace_audio=True),
        )
        await ctrl.start()
        ctrl.start_opening_turn()
        for _ in range(50):
            if ctrl.audio_down:
                break
            await asyncio.sleep(0.01)
        assert ctrl.audio_down
        await asyncio.sleep(0.05)
        frames_early = len(ctrl.audio_down)
        assert frames_early < 30
        await ctrl.trigger_barge_in()
        await ctrl.wait_for_turn()
        await ctrl.close()

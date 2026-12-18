import asyncio
import logging
import threading
import time
from types import SimpleNamespace

import pytest

from voice_agent.app_main import make_live_gpu_worker
from voice_agent.gpu_worker import (
    DEFAULT_STALL_GRACE_S,
    DEFAULT_STALL_S,
    EXIT_GPU_OOM,
    EXIT_GPU_STALL,
    PRIORITY_NORMAL,
    STALL_ENV,
    STALL_GRACE_ENV,
    GpuWorker,
    is_oom_error,
    read_stall_grace_s,
    read_stall_limit_s,
)
from voice_agent.models.qwen_asr import QwenFinalSTT, asr_stall_limit_s

pytestmark = pytest.mark.unit


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


class Probe:
    def __init__(self) -> None:
        self.exits: list[int] = []
        self.clears = 0

    def exit(self, code: int) -> None:
        self.exits.append(code)

    def clear(self) -> None:
        self.clears += 1


def make_worker(probe: Probe, clock: Clock, **kwargs) -> GpuWorker:
    return GpuWorker(
        stall_limit_s=8.0,
        stall_grace_s=3.0,
        exit_fn=probe.exit,
        clear_cache_fn=probe.clear,
        clock=clock,
        poll_s=3600.0,
        **kwargs,
    )


async def start_blocked(worker: GpuWorker, *, long_job: bool = False, **submit_kwargs):
    started = threading.Event()
    release = threading.Event()

    def hold() -> int:
        started.set()
        release.wait(timeout=5.0)
        return 1

    if submit_kwargs:
        task = asyncio.create_task(
            worker.run_job(
                PRIORITY_NORMAL,
                hold,
                label=submit_kwargs.pop("label", "hold"),
                long_job=long_job,
                **submit_kwargs,
            )
        )
    else:
        submit = worker.run_long if long_job else worker.run_with_priority
        task = asyncio.create_task(submit(PRIORITY_NORMAL, hold))
    assert await asyncio.to_thread(started.wait, 2.0)
    return task, release


async def test_stall_flags_once_then_exits_75_after_grace():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    task, release = await start_blocked(worker)
    try:
        clock.now += 7.9
        worker.check_stall()
        assert probe.clears == 0
        clock.now += 0.2
        worker.check_stall()
        assert probe.exits == []
        clock.now += 2.0
        worker.check_stall()
        assert probe.exits == []
        clock.now += 1.1
        worker.check_stall()
        assert probe.exits == [EXIT_GPU_STALL]
        assert probe.clears == 0
    finally:
        release.set()
        await task
        worker.close()


async def test_stall_recovering_during_grace_does_not_exit():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    task, release = await start_blocked(worker)
    try:
        clock.now += 9.0
        worker.check_stall()
        assert probe.exits == []
    finally:
        release.set()
        await task
    clock.now += 10.0
    worker.check_stall()
    assert probe.exits == []
    worker.close()


async def test_long_job_is_exempt_from_the_watchdog():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    task, release = await start_blocked(worker, long_job=True)
    try:
        clock.now += 600.0
        worker.check_stall()
        clock.now += 600.0
        worker.check_stall()
        assert probe.clears == 0
        assert probe.exits == []
    finally:
        release.set()
        await task
        worker.close()


async def test_idle_worker_never_trips():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    clock.now += 1000.0
    worker.check_stall()
    worker.close()
    assert probe.clears == 0
    assert probe.exits == []


async def test_worker_without_limit_has_no_watchdog():
    probe, clock = Probe(), Clock()
    worker = GpuWorker(exit_fn=probe.exit, clear_cache_fn=probe.clear, clock=clock)
    task, release = await start_blocked(worker)
    try:
        clock.now += 1000.0
        worker.check_stall()
        assert probe.exits == []
        assert probe.clears == 0
    finally:
        release.set()
        await task
        worker.close()


async def test_watchdog_thread_exits_the_stuck_worker_in_real_time():
    probe = Probe()
    fired = threading.Event()

    def exit_fn(code: int) -> None:
        probe.exit(code)
        fired.set()

    worker = GpuWorker(
        stall_limit_s=0.05,
        stall_grace_s=0.05,
        exit_fn=exit_fn,
        clear_cache_fn=probe.clear,
        poll_s=0.01,
    )
    task, release = await start_blocked(worker)
    try:
        assert await asyncio.to_thread(fired.wait, 3.0)
        assert probe.exits == [EXIT_GPU_STALL]
        assert probe.clears == 0
    finally:
        release.set()
        await task
        worker.close()


async def test_real_time_long_job_survives_the_watchdog():
    probe = Probe()
    worker = GpuWorker(
        stall_limit_s=0.05,
        stall_grace_s=0.05,
        exit_fn=probe.exit,
        clear_cache_fn=probe.clear,
        poll_s=0.01,
    )
    try:
        await worker.run_long(PRIORITY_NORMAL, time.sleep, 0.4)
    finally:
        worker.close()
    assert probe.exits == []
    assert probe.clears == 0


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (MemoryError(), True),
        (RuntimeError("[metal::malloc] Attempting to allocate 99 bytes"), True),
        (RuntimeError("Failed to allocate buffer"), True),
        (RuntimeError("kIOGPUCommandBufferCallbackErrorOutOfMemory"), True),
        (RuntimeError("shape mismatch"), False),
        (ValueError("out of memory"), False),
    ],
)
def test_is_oom_error(exc, expected):
    assert is_oom_error(exc) is expected


@pytest.mark.parametrize("raiser", [MemoryError, lambda: RuntimeError("[metal::malloc] boom")])
async def test_oom_in_live_worker_fails_the_job_then_exits_76(raiser):
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock, exit_on_oom=True)

    def boom() -> None:
        raise raiser()

    try:
        with pytest.raises((MemoryError, RuntimeError)):
            await worker.run(boom)
        await asyncio.to_thread(worker.close)
    finally:
        worker.close()
    assert probe.exits == [EXIT_GPU_OOM]
    assert probe.clears == 1


async def test_oom_in_non_live_worker_fails_the_job_without_exiting():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)

    def boom() -> None:
        raise MemoryError

    with pytest.raises(MemoryError):
        await worker.run(boom)
    assert await worker.run(lambda: 5) == 5
    worker.close()
    assert probe.exits == []
    assert probe.clears == 1


async def test_non_oom_failure_never_exits():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock, exit_on_oom=True)

    def boom() -> None:
        raise ValueError("nope")

    with pytest.raises(ValueError):
        await worker.run(boom)
    worker.close()
    assert probe.exits == []
    assert probe.clears == 0


def test_read_stall_limit_env(monkeypatch):
    monkeypatch.delenv(STALL_ENV, raising=False)
    assert read_stall_limit_s() == DEFAULT_STALL_S
    monkeypatch.setenv(STALL_ENV, "2.5")
    assert read_stall_limit_s() == 2.5
    monkeypatch.setenv(STALL_ENV, "junk")
    assert read_stall_limit_s() == DEFAULT_STALL_S
    monkeypatch.setenv(STALL_ENV, "0")
    assert read_stall_limit_s() is None


def test_new_defaults():
    assert DEFAULT_STALL_S == 20.0
    assert DEFAULT_STALL_GRACE_S == 10.0


def test_read_stall_grace_env(monkeypatch):
    monkeypatch.delenv(STALL_GRACE_ENV, raising=False)
    assert read_stall_grace_s() == DEFAULT_STALL_GRACE_S
    monkeypatch.setenv(STALL_GRACE_ENV, "4.5")
    assert read_stall_grace_s() == 4.5
    monkeypatch.setenv(STALL_GRACE_ENV, "junk")
    assert read_stall_grace_s() == DEFAULT_STALL_GRACE_S
    monkeypatch.setenv(STALL_GRACE_ENV, "-1")
    assert read_stall_grace_s() == DEFAULT_STALL_GRACE_S
    monkeypatch.setenv(STALL_GRACE_ENV, "0")
    assert read_stall_grace_s() == 0.0


def test_live_worker_reads_both_env_overrides(monkeypatch):
    monkeypatch.setenv(STALL_ENV, "3")
    monkeypatch.setenv(STALL_GRACE_ENV, "2")
    worker = make_live_gpu_worker()
    try:
        assert worker.stall_limit_s == 3.0
        assert worker._stall_grace_s == 2.0
    finally:
        worker.close()


async def test_per_job_limit_overrides_the_default():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    task, release = await start_blocked(worker, stall_limit_s=30.0)
    try:
        clock.now += 29.9
        worker.check_stall()
        clock.now += 20.0
        worker.check_stall()
        assert probe.exits == []
        clock.now += 3.1
        worker.check_stall()
        assert probe.exits == [EXIT_GPU_STALL]
    finally:
        release.set()
        await task
        worker.close()


async def test_per_job_limit_can_be_tighter_than_the_default():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    task, release = await start_blocked(worker, stall_limit_s=2.0)
    try:
        clock.now += 2.5
        worker.check_stall()
        clock.now += 3.1
        worker.check_stall()
        assert probe.exits == [EXIT_GPU_STALL]
    finally:
        release.set()
        await task
        worker.close()


async def test_heartbeat_prevents_stall_while_progress_continues_and_trips_when_it_stops():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    task, release = await start_blocked(worker)
    try:
        for _ in range(5):
            clock.now += 6.0
            worker.heartbeat()
            worker.check_stall()
        assert probe.exits == []
        clock.now += 8.1
        worker.check_stall()
        clock.now += 3.1
        worker.check_stall()
        assert probe.exits == [EXIT_GPU_STALL]
    finally:
        release.set()
        await task
        worker.close()


async def test_heartbeat_during_grace_clears_the_stall():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    task, release = await start_blocked(worker)
    try:
        clock.now += 8.5
        worker.check_stall()
        worker.heartbeat()
        clock.now += 1.0
        worker.check_stall()
        clock.now += 8.0
        worker.check_stall()
        clock.now += 1.0
        worker.check_stall()
        assert probe.exits == []
    finally:
        release.set()
        await task
        worker.close()


async def test_critical_logs_carry_label_elapsed_priority_queue_and_stack(caplog):
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    task, release = await start_blocked(worker, label="my-slow-job")
    queued = asyncio.create_task(worker.run(lambda: 1))
    await asyncio.sleep(0.05)
    try:
        with caplog.at_level(logging.CRITICAL):
            clock.now += 8.5
            worker.check_stall()
            clock.now += 3.5
            worker.check_stall()
        assert len(caplog.records) == 2
        for record in caplog.records:
            text = record.getMessage()
            assert "job=my-slow-job" in text
            assert "priority=10" in text
            assert "queue_depth=1" in text
            assert "release.wait" in text
        assert "elapsed=8.5s" in caplog.records[0].getMessage()
        assert "elapsed=12.0s" in caplog.records[1].getMessage()
    finally:
        release.set()
        await task
        await queued
        worker.close()


async def test_default_label_is_the_callable_qualname(caplog):
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    task, release = await start_blocked(worker)
    try:
        with caplog.at_level(logging.CRITICAL):
            clock.now += 8.5
            worker.check_stall()
        assert "start_blocked.<locals>.hold" in caplog.records[0].getMessage()
    finally:
        release.set()
        await task
        worker.close()


async def test_two_slow_jobs_first_recovers_second_exceeds_limit_plus_grace():
    probe, clock = Probe(), Clock()
    worker = make_worker(probe, clock)
    task, release = await start_blocked(worker)
    clock.now += 8.1
    worker.check_stall()
    release.set()
    await task
    worker.check_stall()
    assert probe.exits == []
    task2, release2 = await start_blocked(worker)
    try:
        clock.now += 8.5
        worker.check_stall()
        assert probe.exits == []
        clock.now += 2.0
        worker.check_stall()
        assert probe.exits == []
        clock.now += 1.1
        worker.check_stall()
        assert probe.exits == [EXIT_GPU_STALL]
    finally:
        release2.set()
        await task2
        worker.close()


@pytest.mark.parametrize(
    ("audio_s", "default_s", "expected"),
    [
        (0.5, 20.0, 20.0),
        (10.0, 20.0, 30.0),
        (60.0, 20.0, 120.0),
        (600.0, 20.0, 120.0),
        (1.0, 150.0, 150.0),
    ],
)
def test_asr_stall_limit_scales_with_audio(audio_s, default_s, expected):
    assert asr_stall_limit_s(audio_s, default_s) == expected


async def test_asr_transcribe_submits_a_scaled_stall_limit():
    seen: list[float | None] = []
    clock = Clock()

    class Model:
        def generate(self, audio, *, language, hotwords=None):
            return SimpleNamespace(text="hi")

    worker = make_worker(Probe(), clock)
    real_submit = worker._submit

    async def spy(priority, long_job, label, stall_limit_s, fn, args, kwargs):
        seen.append(stall_limit_s)
        return await real_submit(priority, long_job, label, stall_limit_s, fn, args, kwargs)

    worker._submit = spy
    stt = QwenFinalSTT(worker, model=Model())
    try:
        await stt.transcribe(b"\x00" * 32000)
        await stt.transcribe(b"\x00" * 32000 * 120)
    finally:
        worker.close()
    assert seen == [12.0, 120.0]


async def test_asr_warm_up_decodes_silence_through_the_long_path():
    calls: list[int] = []
    probe, clock = Probe(), Clock()

    class Model:
        def generate(self, audio, *, language, hotwords=None):
            calls.append(len(audio))
            return SimpleNamespace(text="")

    worker = make_worker(probe, clock)
    stt = QwenFinalSTT(worker, model=Model())
    try:
        await stt.warm_up()
    finally:
        worker.close()
    assert calls == [8000]


async def test_asr_warm_up_failure_logs_a_warning_and_does_not_raise(caplog):
    class Model:
        def generate(self, audio, *, language, hotwords=None):
            raise RuntimeError("cold")

    worker = make_worker(Probe(), Clock())
    stt = QwenFinalSTT(worker, model=Model())
    try:
        with caplog.at_level(logging.WARNING):
            await stt.warm_up()
    finally:
        worker.close()
    assert any(r.levelno == logging.WARNING and "warm-up" in r.getMessage() for r in caplog.records)


def test_live_worker_is_watched_and_exits_on_oom(monkeypatch):
    monkeypatch.setenv(STALL_ENV, "3")
    worker = make_live_gpu_worker()
    try:
        assert worker._stall_limit_s == 3.0
        assert worker._exit_on_oom is True
    finally:
        worker.close()


def test_main_binds_loopback_and_caps_websocket_messages(monkeypatch):
    from voice_agent import app_main

    captured: dict = {}
    monkeypatch.setattr(app_main.uvicorn, "run", lambda app, **kw: captured.update(kw))
    monkeypatch.setattr(app_main, "create_server_app", lambda **kw: object())
    assert app_main.main(["--fake-models", "--port", "8899"]) == 0
    assert captured == {
        "host": "127.0.0.1",
        "port": 8899,
        "ws_max_size": app_main.WS_MAX_MESSAGE_BYTES,
    }


def test_main_startup_banner_uses_product_name(monkeypatch, caplog):
    import logging

    from voice_agent import app_main

    monkeypatch.setattr(app_main.uvicorn, "run", lambda app, **kw: None)
    monkeypatch.setattr(app_main, "create_server_app", lambda **kw: object())
    with caplog.at_level(logging.INFO, logger=app_main.logger.name):
        assert app_main.main(["--fake-models", "--port", "8899"]) == 0
    banners = [r.getMessage() for r in caplog.records if r.getMessage().startswith("starting")]
    assert banners
    assert all("Buddy" in b and "voice agent" not in b.lower() for b in banners)

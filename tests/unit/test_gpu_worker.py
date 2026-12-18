import asyncio
import threading
import time

import pytest

from voice_agent.gpu_worker import GpuWorker

pytestmark = pytest.mark.unit


async def test_gpu_worker_serializes_concurrent_calls_on_one_thread():
    with GpuWorker() as worker:
        active = 0
        max_active = 0
        thread_ids: set[int] = set()
        order: list[int] = []

        def work(idx: int) -> int:
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            thread_ids.add(threading.get_ident())
            time.sleep(0.01)
            order.append(idx)
            active -= 1
            return idx * 2

        results = await asyncio.gather(*(worker.run(work, i) for i in range(5)))

    assert results == [0, 2, 4, 6, 8]
    assert max_active == 1
    assert thread_ids == {worker.thread_id}
    assert order == [0, 1, 2, 3, 4]


async def test_gpu_worker_propagates_exceptions_and_keeps_running():
    with GpuWorker() as worker:

        def fail() -> None:
            raise ValueError("boom")

        with pytest.raises(ValueError, match="boom"):
            await worker.run(fail)

        assert await worker.run(lambda: 42) == 42


async def test_gpu_worker_rejects_work_after_close():
    worker = GpuWorker()
    worker.close()
    with pytest.raises(RuntimeError, match="closed"):
        await worker.run(lambda: 1)


async def test_gpu_worker_survives_closed_loop_race_during_resolve():
    from voice_agent.gpu_worker import PRIORITY_NORMAL, _Job

    class _ClosingLoop:
        def is_closed(self) -> bool:
            return False

        def call_soon_threadsafe(self, *_args, **_kwargs) -> None:
            raise RuntimeError("Event loop is closed")

    def boom() -> int:
        raise ValueError("job failed")

    with GpuWorker() as worker:
        real_loop = asyncio.get_running_loop()
        for fn in (lambda: 7, boom):
            done_fut: asyncio.Future[int] = real_loop.create_future()
            job = _Job(
                fn=fn,
                args=(),
                kwargs={},
                loop=_ClosingLoop(),  # type: ignore[arg-type]
                future=done_fut,
            )
            worker._queue.put((PRIORITY_NORMAL, next(worker._seq), job))
        result = await asyncio.wait_for(worker.run(lambda: 99), timeout=1.0)
        assert result == 99


async def test_gpu_worker_priority_order_runs_stt_then_normal_then_prefill():
    from voice_agent.gpu_worker import PRIORITY_NORMAL, PRIORITY_PREFILL, PRIORITY_STT

    started = threading.Event()
    release = threading.Event()
    order: list[str] = []

    def hold() -> None:
        order.append("hold_start")
        started.set()
        release.wait(timeout=2.0)
        order.append("hold_end")

    with GpuWorker() as worker:
        blocker = asyncio.create_task(worker.run(hold))
        assert await asyncio.to_thread(started.wait, 2.0)

        t_prefill = asyncio.create_task(
            worker.run_with_priority(PRIORITY_PREFILL, lambda: order.append("prefill"))
        )
        t_normal = asyncio.create_task(
            worker.run_with_priority(PRIORITY_NORMAL, lambda: order.append("normal"))
        )
        t_stt = asyncio.create_task(
            worker.run_with_priority(PRIORITY_STT, lambda: order.append("stt"))
        )
        await asyncio.sleep(0)
        release.set()
        await asyncio.gather(blocker, t_prefill, t_normal, t_stt)

    assert order == ["hold_start", "hold_end", "stt", "normal", "prefill"]


async def test_gpu_worker_close_fails_queued_and_stalled_jobs_without_hanging():
    started = threading.Event()
    release = threading.Event()

    def stalled() -> int:
        started.set()
        release.wait(timeout=5.0)
        return 1

    worker = GpuWorker()
    try:
        stalled_task = asyncio.create_task(worker.run(stalled))
        assert await asyncio.to_thread(started.wait, 2.0)
        queued_task = asyncio.create_task(worker.run(lambda: 2))
        await asyncio.sleep(0)

        worker.close(timeout=0.05)

        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(queued_task, timeout=0.5)
        with pytest.raises(RuntimeError, match="closed"):
            await asyncio.wait_for(stalled_task, timeout=0.5)
    finally:
        release.set()


async def test_gpu_worker_close_racing_run_with_priority_never_hangs():
    worker = GpuWorker()
    close_thread = threading.Thread(target=worker.close, kwargs={"timeout": 0.2})

    class RacingSeq:
        def __init__(self) -> None:
            self._n = 0
            self._raced = False

        def __next__(self) -> int:
            self._n += 1
            if not self._raced:
                self._raced = True
                close_thread.start()
                close_thread.join(timeout=0.05)
            return self._n

    worker._seq = RacingSeq()  # type: ignore[assignment]
    try:
        try:
            result = await asyncio.wait_for(worker.run(lambda: 42), timeout=0.5)
            assert result == 42
        except RuntimeError as exc:
            assert "closed" in str(exc)
    finally:
        close_thread.join(timeout=1.0)

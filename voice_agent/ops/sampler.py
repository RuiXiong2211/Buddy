import asyncio
import contextlib
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

STATS_ENV = "VOICE_AGENT_STATS_JSONL"
INTERVAL_ENV = "VOICE_AGENT_STATS_INTERVAL_S"
DEFAULT_INTERVAL_S = 10.0
LAG_TICK_S = 0.1
_MB = 1024 * 1024


def read_mlx_memory_mb() -> tuple[float | None, float | None]:
    mx = sys.modules.get("mlx.core")
    if mx is None:
        return None, None
    try:
        return mx.get_active_memory() / _MB, mx.get_peak_memory() / _MB
    except Exception:
        return None, None


def take_sample(
    process: psutil.Process,
    loop_lag_ms: float,
    *,
    now: float | None = None,
    mlx_fn: Callable[[], tuple[float | None, float | None]] = read_mlx_memory_mb,
) -> dict[str, Any]:
    active, peak = mlx_fn()
    return {
        "t": time.time() if now is None else now,
        "rss_mb": round(process.memory_info().rss / _MB, 1),
        "mlx_active_mb": None if active is None else round(active, 1),
        "mlx_peak_mb": None if peak is None else round(peak, 1),
        "swap_used_mb": round(psutil.swap_memory().used / _MB, 1),
        "fds": process.num_fds(),
        "loop_lag_ms": round(loop_lag_ms, 1),
    }


class StatsSampler:
    def __init__(self, path: Path, interval_s: float = DEFAULT_INTERVAL_S) -> None:
        self._path = path
        self._interval_s = interval_s
        self._process = psutil.Process(os.getpid())
        self._lag_max_ms = 0.0
        self._tasks: list[asyncio.Task[None]] = []

    def start(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._tasks = [
            asyncio.create_task(self._watch_lag()),
            asyncio.create_task(self._write_samples()),
        ]

    async def stop(self) -> None:
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks = []

    async def _watch_lag(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            started = loop.time()
            await asyncio.sleep(LAG_TICK_S)
            lag_ms = (loop.time() - started - LAG_TICK_S) * 1000.0
            self._lag_max_ms = max(self._lag_max_ms, lag_ms)

    async def _write_samples(self) -> None:
        while True:
            await asyncio.sleep(self._interval_s)
            sample = take_sample(self._process, self._lag_max_ms)
            self._lag_max_ms = 0.0
            with self._path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(sample) + "\n")


def sampler_from_env() -> StatsSampler | None:
    raw = os.environ.get(STATS_ENV, "").strip()
    if not raw:
        return None
    try:
        interval = float(os.environ.get(INTERVAL_ENV, ""))
    except ValueError:
        interval = DEFAULT_INTERVAL_S
    return StatsSampler(Path(raw).expanduser(), max(0.05, interval))

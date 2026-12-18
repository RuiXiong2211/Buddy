import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable
from typing import Any

DEFAULT_MAX_RATE = 2.0
DEFAULT_LEAD_S = 0.5
DEFAULT_MAX_AHEAD_S = 3.0


def should_pace_tts(tts: Any, pace_audio: bool | None) -> bool:
    if pace_audio is not None:
        return pace_audio
    return type(tts).__name__ == "KokoroTTS"


class AudioPacer:
    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        enabled: bool = True,
        max_rate: float = DEFAULT_MAX_RATE,
        lead_s: float = DEFAULT_LEAD_S,
        max_ahead_s: float = DEFAULT_MAX_AHEAD_S,
        sleep_fn: Callable[[float], Awaitable[None]] | None = None,
    ) -> None:
        self._clock = clock
        self._enabled = enabled
        self._max_rate = max_rate
        self._lead_s = max(0.0, lead_s)
        self._max_ahead_s = max(0.0, max_ahead_s)
        self._sleep_fn = sleep_fn
        self._start_s: float | None = None
        self._acked_ms: int = 0
        self._ack_event = asyncio.Event()

    @property
    def enabled(self) -> bool:
        return self._enabled

    def reset(self) -> None:
        self._start_s = None
        self._acked_ms = 0
        self._ack_event = asyncio.Event()

    def note_ack(self, played_ms: int) -> None:
        if played_ms > self._acked_ms:
            self._acked_ms = played_ms
            self._ack_event.set()

    def compute_delay_s(self, sent_ms: int) -> float:
        if not self._enabled or sent_ms <= 0 or self._start_s is None:
            return 0.0
        sent_s = sent_ms / 1000.0
        elapsed_s = max(0.0, self._clock() - self._start_s)
        rate_wait = 0.0
        if self._max_rate > 0.0 and sent_s > self._lead_s:
            rate_target = (sent_s - self._lead_s) / self._max_rate
            rate_wait = max(0.0, rate_target - elapsed_s)
        buf_wait = 0.0
        if self._max_ahead_s > 0.0:
            played_s = max(self._acked_ms / 1000.0, elapsed_s)
            ahead_s = sent_s - played_s
            buf_wait = max(0.0, ahead_s - self._max_ahead_s)
        return max(rate_wait, buf_wait)

    async def wait_for_send(self, sent_ms: int, cancel_event: asyncio.Event) -> bool:
        if cancel_event.is_set():
            return False
        if not self._enabled:
            return True
        if sent_ms <= 0:
            if self._start_s is None:
                self._start_s = self._clock()
            return True
        if self._start_s is None:
            self._start_s = self._clock()
        loop = asyncio.get_running_loop()
        while True:
            if cancel_event.is_set():
                return False
            delay_s = self.compute_delay_s(sent_ms)
            if delay_s <= 0.0:
                return True
            if self._sleep_fn is not None:
                await self._sleep_fn(delay_s)
                if cancel_event.is_set():
                    return False
                continue
            self._ack_event.clear()
            cancel_task = asyncio.create_task(cancel_event.wait())
            ack_task = asyncio.create_task(self._ack_event.wait())
            before_loop = loop.time()
            before_clock = self._clock()
            try:
                await asyncio.wait(
                    (cancel_task, ack_task),
                    timeout=delay_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
            finally:
                for task in (cancel_task, ack_task):
                    if not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
            if cancel_event.is_set():
                return False
            if (
                self._clock is not time.monotonic
                and self._clock() == before_clock
                and (loop.time() - before_loop) >= delay_s * 0.9
            ):
                return True

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

SignalName = Literal["wrap_up", "time_up", "green", "yellow", "red", "overtime"]


@dataclass(frozen=True, slots=True)
class TimerSignal:
    signal: SignalName
    elapsed_ms: int


class Timekeeper:
    def __init__(
        self,
        *,
        wrap_up_at_s: int | None = 3300,
        target_s: int | None = 3600,
        thresholds: Sequence[tuple[SignalName, int]] = (),
        clock: Callable[[], float] = time.monotonic,
        initial_elapsed_ms: int = 0,
    ) -> None:
        self._wrap_up_ms = None if wrap_up_at_s is None else wrap_up_at_s * 1000
        self._target_ms = None if target_s is None else target_s * 1000
        self._thresholds: list[tuple[SignalName, int]] = [
            (name, sec * 1000) for name, sec in thresholds if sec > 0
        ]
        self._clock = clock
        self._accumulated_ms = initial_elapsed_ms
        self._started_at: float | None = None
        self._wrap_up_emitted = (
            self._wrap_up_ms is not None and initial_elapsed_ms >= self._wrap_up_ms
        )
        self._time_up_emitted = (
            self._target_ms is not None and initial_elapsed_ms >= self._target_ms
        )
        self._emitted_thresholds: set[SignalName] = {
            name for name, ms in self._thresholds if initial_elapsed_ms >= ms
        }

    @property
    def is_running(self) -> bool:
        return self._started_at is not None

    @property
    def elapsed_ms(self) -> int:
        if self._started_at is None:
            return self._accumulated_ms
        delta_ms = int(round((self._clock() - self._started_at) * 1000))
        return self._accumulated_ms + max(0, delta_ms)

    def start(self) -> None:
        if self._started_at is None:
            self._started_at = self._clock()

    def freeze(self) -> None:
        if self._started_at is None:
            return
        self._accumulated_ms = self.elapsed_ms
        self._started_at = None

    def resume(self) -> None:
        self.start()

    def poll(self) -> list[TimerSignal]:
        if self._started_at is None:
            return []
        now_ms = self.elapsed_ms
        signals: list[TimerSignal] = []
        if (
            self._wrap_up_ms is not None
            and not self._wrap_up_emitted
            and now_ms >= self._wrap_up_ms
        ):
            self._wrap_up_emitted = True
            signals.append(TimerSignal(signal="wrap_up", elapsed_ms=now_ms))
        if self._target_ms is not None and not self._time_up_emitted and now_ms >= self._target_ms:
            self._time_up_emitted = True
            signals.append(TimerSignal(signal="time_up", elapsed_ms=now_ms))
        for name, threshold_ms in self._thresholds:
            if name not in self._emitted_thresholds and now_ms >= threshold_ms:
                self._emitted_thresholds.add(name)
                signals.append(TimerSignal(signal=name, elapsed_ms=now_ms))
        return signals

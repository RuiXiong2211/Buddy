import pytest

from voice_agent.session.timekeeper import Timekeeper, TimerSignal

pytestmark = pytest.mark.unit


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_emits_wrap_up_at_55_min_and_time_up_at_60_min_once():
    clock = FakeClock()
    tk = Timekeeper(clock=clock)
    tk.start()

    clock.advance(3299)
    assert tk.poll() == []

    clock.advance(1)
    assert tk.poll() == [TimerSignal(signal="wrap_up", elapsed_ms=3_300_000)]
    assert tk.poll() == []

    clock.advance(299)
    assert tk.poll() == []

    clock.advance(1)
    assert tk.poll() == [TimerSignal(signal="time_up", elapsed_ms=3_600_000)]
    assert tk.poll() == []

    clock.advance(600)
    assert tk.is_running
    assert tk.elapsed_ms == 4_200_000
    assert tk.poll() == []


def test_freezes_while_paused_or_reconnecting_and_never_emits_frozen():
    clock = FakeClock()
    tk = Timekeeper(clock=clock)
    tk.start()

    clock.advance(1800)
    assert tk.elapsed_ms == 1_800_000
    tk.freeze()

    clock.advance(3600)
    assert tk.elapsed_ms == 1_800_000
    assert tk.poll() == []

    tk.resume()
    clock.advance(1499)
    assert tk.poll() == []

    clock.advance(1)
    assert tk.poll() == [TimerSignal(signal="wrap_up", elapsed_ms=3_300_000)]

    tk.freeze()
    clock.advance(600)
    assert tk.poll() == []

    tk.resume()
    clock.advance(300)
    assert tk.poll() == [TimerSignal(signal="time_up", elapsed_ms=3_600_000)]


def test_jump_across_both_thresholds_emits_in_order_once():
    clock = FakeClock()
    tk = Timekeeper(clock=clock)
    tk.start()
    clock.advance(3700)
    assert tk.poll() == [
        TimerSignal(signal="wrap_up", elapsed_ms=3_700_000),
        TimerSignal(signal="time_up", elapsed_ms=3_700_000),
    ]
    assert tk.poll() == []


def test_no_signals_when_thresholds_disabled():
    clock = FakeClock()
    tk = Timekeeper(wrap_up_at_s=None, target_s=None, clock=clock)
    tk.start()
    clock.advance(10_000)
    assert tk.poll() == []
    assert tk.elapsed_ms == 10_000_000


def test_resume_after_wrap_up_skips_wrap_up_and_still_emits_time_up():
    clock = FakeClock()
    tk = Timekeeper(clock=clock, initial_elapsed_ms=3_400_000)
    tk.start()
    assert tk.poll() == []

    clock.advance(200)
    assert tk.poll() == [TimerSignal(signal="time_up", elapsed_ms=3_600_000)]
    assert tk.poll() == []


def test_resume_after_time_up_emits_neither_signal():
    clock = FakeClock()
    tk = Timekeeper(clock=clock, initial_elapsed_ms=3_700_000)
    tk.start()
    assert tk.poll() == []
    clock.advance(300)
    assert tk.poll() == []

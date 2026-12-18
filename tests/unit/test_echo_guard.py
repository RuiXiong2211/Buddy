import pytest

from voice_agent.session.echo_guard import EchoGuard

pytestmark = pytest.mark.unit


def test_speaking_open_speaker_requires_200ms_sustained_at_0_5():
    guard = EchoGuard()
    decisions = [guard.update(0.5, 20, agent_speaking=True) for _ in range(10)]
    assert decisions == [False] * 9 + [True]


def test_idle_requires_100ms_sustained():
    guard = EchoGuard()
    decisions = [guard.update(0.5, 20, agent_speaking=False) for _ in range(5)]
    assert decisions == [False] * 4 + [True]


def test_headphones_mode_uses_100ms_even_while_speaking():
    guard = EchoGuard(headphones=True)
    decisions = [guard.update(0.5, 20, agent_speaking=True) for _ in range(5)]
    assert decisions == [False] * 4 + [True]


def test_below_threshold_resets_sustained_window():
    guard = EchoGuard()
    for _ in range(9):
        assert not guard.update(0.8, 20, agent_speaking=True)
    assert not guard.update(0.499, 20, agent_speaking=True)
    assert guard.sustained_ms == 0
    for _ in range(9):
        assert not guard.update(0.8, 20, agent_speaking=True)
    assert guard.update(0.8, 20, agent_speaking=True)


def test_silero_32ms_windows_thresholds():
    speaking = EchoGuard()
    assert [speaking.update(0.9, 32, agent_speaking=True) for _ in range(7)] == [
        False,
        False,
        False,
        False,
        False,
        False,
        True,
    ]
    idle = EchoGuard()
    assert [idle.update(0.9, 32, agent_speaking=False) for _ in range(4)] == [
        False,
        False,
        False,
        True,
    ]

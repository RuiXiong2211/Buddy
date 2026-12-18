import pytest

from voice_agent.session.state import (
    InvalidTransitionError,
    SessionState,
    SessionStateMachine,
)

pytestmark = pytest.mark.unit


def test_valid_lifecycle_transitions():
    sm = SessionStateMachine()
    assert sm.state == SessionState.IDLE
    assert not sm.is_active

    sm.transition(SessionState.ACTIVE_LISTENING)
    assert sm.is_active

    sm.transition(SessionState.ACTIVE_THINKING)
    sm.transition(SessionState.ACTIVE_SPEAKING)
    sm.transition(SessionState.ACTIVE_LISTENING)

    sm.transition(SessionState.DISCONNECTED_GRACE)
    assert not sm.is_active
    sm.transition(SessionState.ACTIVE_LISTENING)

    sm.transition(SessionState.DISCONNECTED_GRACE)
    sm.transition(SessionState.PAUSED)
    sm.transition(SessionState.ACTIVE_LISTENING)
    sm.transition(SessionState.PAUSED)
    sm.transition(SessionState.ENDED)
    assert sm.state == SessionState.ENDED


@pytest.mark.parametrize(
    ("start", "target"),
    [
        (SessionState.IDLE, SessionState.ACTIVE_THINKING),
        (SessionState.IDLE, SessionState.ACTIVE_SPEAKING),
        (SessionState.IDLE, SessionState.ENDED),
        (SessionState.PAUSED, SessionState.ACTIVE_SPEAKING),
        (SessionState.PAUSED, SessionState.DISCONNECTED_GRACE),
        (SessionState.DISCONNECTED_GRACE, SessionState.ACTIVE_SPEAKING),
        (SessionState.ENDED, SessionState.ACTIVE_LISTENING),
        (SessionState.ENDED, SessionState.PAUSED),
    ],
)
def test_invalid_transitions_raise(start, target):
    sm = SessionStateMachine(initial=start)
    assert not sm.can_transition(target)
    with pytest.raises(InvalidTransitionError):
        sm.transition(target)

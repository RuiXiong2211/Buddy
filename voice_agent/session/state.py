from enum import StrEnum


class SessionState(StrEnum):
    IDLE = "idle"
    ACTIVE_LISTENING = "active_listening"
    ACTIVE_THINKING = "active_thinking"
    ACTIVE_SPEAKING = "active_speaking"
    PAUSED = "paused"
    DISCONNECTED_GRACE = "disconnected_grace"
    ENDED = "ended"


ACTIVE_STATES = frozenset(
    (
        SessionState.ACTIVE_LISTENING,
        SessionState.ACTIVE_THINKING,
        SessionState.ACTIVE_SPEAKING,
    )
)

VALID_TRANSITIONS: dict[SessionState, frozenset[SessionState]] = {
    SessionState.IDLE: frozenset((SessionState.ACTIVE_LISTENING, SessionState.PAUSED)),
    SessionState.ACTIVE_LISTENING: frozenset(
        (
            SessionState.ACTIVE_THINKING,
            SessionState.PAUSED,
            SessionState.DISCONNECTED_GRACE,
            SessionState.ENDED,
        )
    ),
    SessionState.ACTIVE_THINKING: frozenset(
        (
            SessionState.ACTIVE_SPEAKING,
            SessionState.ACTIVE_LISTENING,
            SessionState.PAUSED,
            SessionState.DISCONNECTED_GRACE,
            SessionState.ENDED,
        )
    ),
    SessionState.ACTIVE_SPEAKING: frozenset(
        (
            SessionState.ACTIVE_LISTENING,
            SessionState.PAUSED,
            SessionState.DISCONNECTED_GRACE,
            SessionState.ENDED,
        )
    ),
    SessionState.DISCONNECTED_GRACE: frozenset(
        (
            SessionState.ACTIVE_LISTENING,
            SessionState.PAUSED,
            SessionState.ENDED,
        )
    ),
    SessionState.PAUSED: frozenset((SessionState.ACTIVE_LISTENING, SessionState.ENDED)),
    SessionState.ENDED: frozenset(),
}


class InvalidTransitionError(ValueError):
    pass


class SessionStateMachine:
    def __init__(self, initial: SessionState = SessionState.IDLE) -> None:
        self._state = initial

    @property
    def state(self) -> SessionState:
        return self._state

    @property
    def is_active(self) -> bool:
        return self._state in ACTIVE_STATES

    def can_transition(self, target: SessionState) -> bool:
        return target in VALID_TRANSITIONS[self._state]

    def transition(self, target: SessionState) -> SessionState:
        if not self.can_transition(target):
            raise InvalidTransitionError(f"invalid transition: {self._state} -> {target}")
        self._state = target
        return self._state

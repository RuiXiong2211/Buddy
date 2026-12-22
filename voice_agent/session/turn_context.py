import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from voice_agent.config.modes import ModeConfig
from voice_agent.metrics.format import (
    METRICS_PLAIN_LANGUAGE_RULE,
    SPOKEN_NUMBERS_RULE,
    format_delivery_metrics_for_prompt,
)
from voice_agent.models.protocols import LLM, TTS
from voice_agent.protocol.codec import AudioFrame
from voice_agent.session.echo_guard import EchoGuard
from voice_agent.session.latency import TurnLatencyRecord
from voice_agent.session.playback import (
    PlaybackTracker,
    SynthesizedClause,
    TurnCancel,
    WatchdogConfig,
)
from voice_agent.session.state import ACTIVE_STATES, SessionState, SessionStateMachine
from voice_agent.session.timekeeper import Timekeeper

logger = logging.getLogger(__name__)

OPENING_USER_PROMPT = (
    "Greet the candidate briefly in one natural sentence, then state the system design problem "
    "and ask one opening question to get them started. Do not mention stages, readiness, or "
    "these instructions."
)
OPENING_RETRYABLE_TIMEOUTS = frozenset(("llm_timeout", "tts_timeout"))
WRAP_UP_INSTRUCTION = (
    "Wrap up the interview: stop opening new topics, and ask for the candidate's "
    "summary and the biggest risk."
)
TIME_UP_CLOSING_LINE = (
    "That brings us to the one-hour mark. Feel free to wrap up your final thoughts "
    "or end the session whenever you are ready."
)
FULL_INTERVIEW_S = 3600
SPOKEN_EVAL_PROMPT_SUFFIX = (
    "The speech is finished. Give your spoken Commend, Recommend, Commend evaluation now, "
    "quoting specific numbers from the metrics. Keep it under about 45 seconds when spoken."
)


def build_spoken_evaluation_instruction(metrics: Mapping[str, Any]) -> str:
    metrics_block = format_delivery_metrics_for_prompt(metrics)
    return (
        f"Delivery metrics:\n{metrics_block}\n"
        f"{METRICS_PLAIN_LANGUAGE_RULE}\n"
        f"{SPOKEN_NUMBERS_RULE}\n"
        f"{SPOKEN_EVAL_PROMPT_SUFFIX}"
    )


def time_up_closing_line(target_s: int | None) -> str:
    if target_s is None or target_s == FULL_INTERVIEW_S:
        return TIME_UP_CLOSING_LINE
    return (
        f"That's our {target_s // 60} minutes. Finish your last thought, "
        "or end the session whenever you are ready."
    )


def make_default_timekeeper(mode: ModeConfig, clock: Callable[[], float]) -> Timekeeper:
    return Timekeeper(wrap_up_at_s=mode.wrap_up_at_s, target_s=mode.target_s, clock=clock)


def make_default_echo_guard(mode: ModeConfig, headphones: bool) -> EchoGuard:
    return EchoGuard(
        speaking_ms=mode.barge_in_open_ms,
        idle_ms=100,
        headphones_ms=mode.barge_in_headphones_ms,
        headphones=headphones,
    )


_ACTIVE_TURN_STATES = (SessionState.ACTIVE_THINKING, SessionState.ACTIVE_SPEAKING)
EventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]
AudioCallback = Callable[[AudioFrame], Awaitable[None] | None]


class SendError(Exception):
    pass


async def invoke_send(callback: Callable[[Any], Awaitable[None] | None] | None, item: Any) -> None:
    if callback is None:
        return
    try:
        result = callback(item)
        if inspect.isawaitable(result):
            await result
    except Exception as exc:
        raise SendError(str(exc)) from exc


async def close_async_iter(iterator: Any) -> None:
    aclose = getattr(iterator, "aclose", None)
    if callable(aclose) and inspect.isawaitable(res := aclose()):
        await res


def forward_cancel(source: TurnCancel, target: TurnCancel) -> asyncio.Task[None]:
    async def _wait() -> None:
        await source.event.wait()
        target.trigger(source.reason or "cancel", source.sent_s or 0.0)

    return asyncio.create_task(_wait())


async def cancel_task(task: asyncio.Task[Any]) -> None:
    if not task.done():
        task.cancel()
        with contextlib.suppress(BaseException):
            await task


async def next_item_with_timeout(
    it: Any,
    limit_s: float,
    turn: "TurnState",
    ctx: "TurnContext",
    timeout_code: str,
    error_code: str,
) -> tuple[bool, Any]:
    next_task: asyncio.Task[Any] = asyncio.create_task(anext(it))
    try:
        done, _ = await asyncio.wait((next_task,), timeout=limit_s)
    except BaseException:
        turn.cancel.trigger("cancel", ctx.clock())
        await cancel_task(next_task)
        raise
    if not done:
        turn.failure = (timeout_code, f"watchdog triggered: {timeout_code}", True)
        turn.cancel.trigger("cancel", ctx.clock())
        await cancel_task(next_task)
        return False, None
    try:
        return True, next_task.result()
    except StopAsyncIteration:
        return False, None
    except Exception as exc:
        logger.exception("%s on turn %s", error_code, turn.turn_id)
        turn.failure = (error_code, str(exc), False)
        turn.cancel.trigger("cancel", ctx.clock())
        return False, None


async def run_with_opening_retry(
    *,
    turn: "TurnState",
    ctx: "TurnContext",
    kv: Any,
    ckpt: Any,
    ckpt_belief: str,
    is_live: Callable[["TurnState"], bool],
    run_attempt: Callable[[], Awaitable[None]],
) -> None:
    if not turn.is_opening:
        await run_attempt()
        return
    outer, attempt = turn.cancel, TurnCancel()
    fwd = forward_cancel(outer, attempt)
    turn.cancel = attempt
    try:
        await run_attempt()
    finally:
        turn.cancel = outer
        await cancel_task(fwd)
    if (
        turn.failure is None
        or turn.failure[0] not in OPENING_RETRYABLE_TIMEOUTS
        or turn.total_synth_bytes > 0
        or not is_live(turn)
        or ctx.state_machine.state not in ACTIVE_STATES
        or ctx.shutdown_event.is_set()
    ):
        return
    logger.warning("opening turn %s timed out (%s); retrying once", turn.turn_id, turn.failure[0])
    await kv.recover_after_failure(ckpt, ckpt_belief, background=False)
    if (
        not await kv.await_pending(turn.cancel.event)
        or not is_live(turn)
        or ctx.state_machine.state not in ACTIVE_STATES
    ):
        turn.failure = None
        return
    turn.failure, turn.last_partial_text = None, None
    turn.clauses.clear()
    kv.invalidate()
    await run_attempt()


@dataclass(frozen=True, slots=True)
class TurnOptions:
    ephemeral_user_message: str | None = None
    max_tokens: int | None = None
    on_delivered: Callable[[], Awaitable[None]] | None = None
    on_failed: Callable[[], Awaitable[None]] | None = None
    prompt_messages: list[dict[str, str]] | None = None
    is_opening: bool = False


@dataclass(slots=True)
class TurnState:
    turn_id: int
    epoch: int
    cancel: TurnCancel
    clauses: list[SynthesizedClause]
    latency: TurnLatencyRecord
    total_synth_bytes: int = 0
    total_synth_ms: int = 0
    chunk_idx: int = 0
    playhead_end_s: float | None = None
    failure: tuple[str, str, bool] | None = None
    failed_emitted: bool = False
    carried_wrap_up: bool = False
    spoke_time_up: bool = False
    ephemeral_user_message: str | None = None
    max_tokens: int | None = None
    on_delivered: Callable[[], Awaitable[None]] | None = None
    on_failed: Callable[[], Awaitable[None]] | None = None
    prompt_messages: list[dict[str, str]] | None = None
    is_opening: bool = False
    last_partial_text: str | None = None


@dataclass(slots=True)
class TurnContext:
    mode: ModeConfig
    llm: LLM
    tts: TTS
    state_machine: SessionStateMachine
    watchdogs: WatchdogConfig
    clock: Callable[[], float]
    get_epoch: Callable[[], int]
    is_ended_emitted: Callable[[], bool]
    shutdown_event: asyncio.Event
    safe_emit: Callable[[dict[str, Any]], Awaitable[None]]
    emit_state: Callable[[bool], Awaitable[None]]
    emit_audio_down: Callable[[AudioFrame], Awaitable[None]]
    poll_timekeeper: Callable[[], Awaitable[None]]
    on_turn_latency: Callable[[TurnLatencyRecord], None] | None = None
    before_turn: Callable[[], Awaitable[None]] | None = None
    on_turn_idle: Callable[[], None] | None = None
    pending_end_of_speech_s: float | None = None
    pending_final_stt_done_s: float | None = None
    turn_id: int = 0
    wrap_up_pending: bool = False
    time_up_pending: bool = False

    def consume_latency(self, turn_id: int, *, opening: bool = False) -> TurnLatencyRecord:
        if opening:
            return TurnLatencyRecord(turn_id=turn_id, opening=True)
        rec = TurnLatencyRecord(
            turn_id=turn_id,
            end_of_speech_s=self.pending_end_of_speech_s,
            final_stt_done_s=self.pending_final_stt_done_s,
        )
        self.pending_end_of_speech_s = None
        self.pending_final_stt_done_s = None
        return rec

    def can_start_opening(
        self,
        *,
        opening_started: bool,
        history_empty: bool,
        has_live_turns: bool,
        in_speech: bool,
    ) -> bool:
        return (
            not opening_started
            and self.mode.opening_turn
            and self.mode.live_turn_taking == "conversational"
            and self.state_machine.state == SessionState.ACTIVE_LISTENING
            and self.turn_id == 0
            and not has_live_turns
            and history_empty
            and not in_speech
        )

    def can_start_evaluation(self, *, has_live_turns: bool) -> bool:
        return self.state_machine.state == SessionState.ACTIVE_LISTENING and not has_live_turns

    def transition_to_listening_sync(self) -> bool:
        if self.state_machine.state in _ACTIVE_TURN_STATES:
            self.state_machine.transition(SessionState.ACTIVE_LISTENING)
            return True
        return False

    async def return_to_listening(self) -> None:
        if self.transition_to_listening_sync():
            await self.emit_state(True)

    def make_state_event(self, elapsed_ms: int) -> dict[str, Any]:
        return {
            "type": "session.state",
            "state": str(self.state_machine.state),
            "session_ms": elapsed_ms,
            "turn_id": self.turn_id,
            "mode": self.mode.name,
        }

    async def poll_signals(self, timekeeper: Timekeeper) -> None:
        for sig in timekeeper.poll():
            if sig.signal == "wrap_up":
                self.wrap_up_pending = True
            elif sig.signal == "time_up":
                self.time_up_pending = True
            await self.safe_emit(
                {"type": "timer.signal", "signal": sig.signal, "elapsed_ms": sig.elapsed_ms}
            )


class LiveTurnTracker:
    def __init__(self) -> None:
        self.entries: list[tuple[asyncio.Task[None], TurnCancel]] = []

    @property
    def has_pending(self) -> bool:
        return bool(self.entries)

    @property
    def latest_task(self) -> asyncio.Task[None] | None:
        return self.entries[-1][0] if self.entries else None

    def register(self, task: asyncio.Task[None], cancel: TurnCancel) -> None:
        entry = (task, cancel)
        self.entries.append(entry)

        def _on_done(done_task: asyncio.Task[None]) -> None:
            if entry in self.entries:
                self.entries.remove(entry)
            if not done_task.cancelled() and (exc := done_task.exception()) is not None:
                logger.error("unhandled turn task exception", exc_info=exc)

        task.add_done_callback(_on_done)

    def cancel_all(self, reason: str, now: float) -> tuple[list[asyncio.Task[None]], bool]:
        live = [(task, cancel) for task, cancel in self.entries if not task.done()]
        if not live:
            return [], False
        triggered = [cancel.trigger(reason, now) for _task, cancel in live]
        return [task for task, _cancel in live], any(triggered)

    def cancel_if_live(self, cancel: TurnCancel | None, reason: str, now: float) -> None:
        if cancel is not None and any(c is cancel and not t.done() for t, c in self.entries):
            cancel.trigger(reason, now)

    async def initiate_cancel(
        self, playback: PlaybackTracker, ctx: TurnContext, reason: str, now: float
    ) -> list[asyncio.Task[None]]:
        tasks, any_triggered = self.cancel_all(reason, now)
        if not tasks or not any_triggered:
            return tasks
        stopped_turn_id = playback.active_turn_id
        playback.stop_accepting_early_ack()
        if stopped_turn_id is not None and not playback.stop_sent_for(stopped_turn_id):
            playback.mark_stop_sent(stopped_turn_id)
            ctx.turn_id += 1
            if reason != "disconnect":
                playback.prepare_ack_waiter(stopped_turn_id)
                await ctx.safe_emit(
                    {"type": "tts.stop", "turn_id": stopped_turn_id, "reason": reason}
                )
        return tasks

    async def cancel_active(
        self,
        playback: PlaybackTracker,
        ctx: TurnContext,
        reason: str,
        clock: Callable[[], float],
    ) -> None:
        while tasks := await self.initiate_cancel(playback, ctx, reason, clock()):
            if pending := [task for task in tasks if not task.done()]:
                await asyncio.wait(pending)

    async def wait_all(self) -> None:
        while self.entries:
            pending = [task for task, _ in list(self.entries) if not task.done()]
            if not pending:
                await asyncio.sleep(0)
                continue
            await asyncio.wait(pending)

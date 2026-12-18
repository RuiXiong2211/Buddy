import asyncio
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from voice_agent.config.modes import ModeConfig
from voice_agent.models.protocols import LLM, TTS, VAD, FinalSTT, StreamingSTT
from voice_agent.session.conversation import (
    Conversation,
    Utterance,
    render_history,
    render_message,
    render_messages,
)
from voice_agent.session.echo_guard import EchoGuard
from voice_agent.session.kv import KvManager
from voice_agent.session.latency import TurnLatencyRecord
from voice_agent.session.output import SessionOutput, build_speech_input, build_turn_context
from voice_agent.session.playback import (
    PlaybackTracker,
    SynthesizedClause,
    TurnCancel,
    WatchdogConfig,
    truncate_to_played_ms,
)
from voice_agent.session.rehydrate import LIVE_CONTEXT_TOKEN_CAP
from voice_agent.session.state import ACTIVE_STATES, SessionState, SessionStateMachine
from voice_agent.session.summary import SUMMARY_TIMEOUT_S, ContextSummary, SummaryManager
from voice_agent.session.timekeeper import Timekeeper
from voice_agent.session.turn_context import (
    OPENING_USER_PROMPT,
    TIME_UP_CLOSING_LINE,
    WRAP_UP_INSTRUCTION,
    AudioCallback,
    EventCallback,
    LiveTurnTracker,
    TurnOptions,
    make_default_echo_guard,
    make_default_timekeeper,
)
from voice_agent.session.turn_runner import TurnRunner

__all__ = [
    "OPENING_USER_PROMPT",
    "TIME_UP_CLOSING_LINE",
    "WRAP_UP_INSTRUCTION",
    "SynthesizedClause",
    "TurnController",
    "Utterance",
    "WatchdogConfig",
    "render_history",
    "render_message",
    "render_messages",
    "truncate_to_played_ms",
]


class TurnController:
    def __init__(
        self,
        *,
        mode: ModeConfig,
        vad: VAD,
        streaming_stt: StreamingSTT,
        final_stt: FinalSTT,
        llm: LLM,
        tts: TTS,
        timekeeper: Timekeeper | None = None,
        echo_guard: EchoGuard | None = None,
        headphones: bool = False,
        watchdogs: WatchdogConfig | None = None,
        clock: Callable[[], float] = time.monotonic,
        on_event: EventCallback | None = None,
        on_audio_down: AudioCallback | None = None,
        on_turn_latency: Callable[[TurnLatencyRecord], None] | None = None,
        tts_sample_rate: int = 24000,
        context_token_cap: int = LIVE_CONTEXT_TOKEN_CAP,
        on_context_summary: Callable[[ContextSummary], Awaitable[None]] | None = None,
        summary_timeout_s: float = SUMMARY_TIMEOUT_S,
    ) -> None:
        self.mode, self.llm, self.tts, self._clock = mode, llm, tts, clock
        self.vad, self.streaming_stt, self.final_stt = vad, streaming_stt, final_stt
        self.tts_sample_rate = tts_sample_rate
        self.timekeeper = timekeeper or make_default_timekeeper(mode, clock)
        self.echo_guard = echo_guard or make_default_echo_guard(mode, headphones)
        self.watchdogs = watchdogs or WatchdogConfig()
        self.state_machine = SessionStateMachine()
        self._lifecycle_lock = asyncio.Lock()
        self._epoch, self._ended_emitted = 0, False
        self._out = SessionOutput(
            on_event=on_event,
            on_audio_down=on_audio_down,
            is_ended_emitted=lambda: self._ended_emitted,
        )
        self.events, self.audio_down = self._out.events, self._out.audio_down
        self._shutdown_event = asyncio.Event()
        self._turns = LiveTurnTracker()
        self._live_turns = self._turns.entries
        self._opening_started, self._opening_cancel = False, None
        self._conversation = Conversation(
            system_prompt=mode.system_prompt, emit=self._out.safe_emit, render=llm.render
        )
        self._kv = KvManager(llm=llm, conversation=self._conversation, emit=self._out.safe_emit)
        self._summary = SummaryManager(
            llm=llm,
            conversation=self._conversation,
            kv=self._kv,
            token_cap=context_token_cap,
            timeout_s=summary_timeout_s,
            on_persist=on_context_summary,
        )
        self._ctx = build_turn_context(self, on_turn_latency=on_turn_latency)
        self._playback = PlaybackTracker(
            clock=clock, watchdogs=self.watchdogs, tts_sample_rate=tts_sample_rate, tts=tts
        )
        self._speech = build_speech_input(self)
        self.received_user_pcm = self._speech.received_user_pcm
        self._runner = TurnRunner(
            conversation=self._conversation, kv=self._kv, playback=self._playback, ctx=self._ctx
        )

    async def _apply_pending_summary(self) -> None:
        await self._summary.apply_pending()

    @property
    def state(self) -> SessionState:
        return self.state_machine.state

    @property
    def turn_id(self) -> int:
        return self._ctx.turn_id

    @turn_id.setter
    def turn_id(self, value: int) -> None:
        self._ctx.turn_id = value

    @property
    def history(self) -> list[dict[str, str]]:
        return self._conversation.history

    @property
    def utterances(self) -> list[Utterance]:
        return self._conversation.utterances

    @property
    def kv_belief(self) -> str | None:
        return self._kv.belief

    @property
    def system_prompt(self) -> str:
        return self._conversation.system_prompt

    @property
    def context_summary(self) -> ContextSummary | None:
        return self._conversation.context_summary

    @property
    def has_pending_tasks(self) -> bool:
        return self._turns.has_pending or self._kv.has_pending or self._summary.has_pending

    def handle_hello(self, message: Mapping[str, Any]) -> None:
        if "headphones" in message:
            self.echo_guard.headphones = bool(message["headphones"])

    async def _emit_state(self, safe: bool = False) -> None:
        await self._out.emit(self._ctx.make_state_event(self.timekeeper.elapsed_ms), safe=safe)

    async def _enter_listening(self, *, resume_clock: bool) -> None:
        async with self._lifecycle_lock:
            self.state_machine.transition(SessionState.ACTIVE_LISTENING)
            self._epoch += 1
            self.timekeeper.resume() if resume_clock else self.timekeeper.start()
            await self._emit_state(False)

    async def _enter_inactive(
        self,
        target: SessionState | None,
        *,
        cancel_reason: str | None = None,
        flush: bool = False,
        shutdown: bool = False,
    ) -> None:
        async with self._lifecycle_lock:
            if target is not None:
                self.state_machine.transition(target)
            self._epoch += 1
            self.timekeeper.freeze()
            self._summary.cancel()
            if shutdown:
                self._shutdown_event.set()
            if cancel_reason is not None:
                await self._cancel_active_turn(cancel_reason)
            if flush:
                await self._speech.flush()
            if shutdown:
                await self._kv.cancel_pending()
                await self._summary.cancel_and_wait()
            await self._summary.apply_pending()
            if target is not None:
                await self._emit_state(True)
                self._ended_emitted = self._ended_emitted or shutdown

    async def start(self) -> None:
        await self._enter_listening(resume_clock=False)

    async def resume(self) -> None:
        await self._enter_listening(resume_clock=True)

    reconnect = resume

    async def pause(self) -> None:
        await self._enter_inactive(SessionState.PAUSED, cancel_reason="pause", flush=True)

    async def disconnect(self) -> None:
        await self._enter_inactive(SessionState.DISCONNECTED_GRACE, cancel_reason="disconnect")

    async def grace_expired(self) -> None:
        await self._enter_inactive(SessionState.PAUSED, flush=True)

    async def end(self) -> None:
        await self._enter_inactive(
            SessionState.ENDED, cancel_reason="cancel", flush=True, shutdown=True
        )

    async def close(self) -> None:
        await self._enter_inactive(None, cancel_reason="cancel", shutdown=True)

    def submit_playback_ack(
        self,
        turn_id: int,
        played_ms: int,
        last_chunk_idx: int | None = None,
        *,
        end_of_turn: bool = False,
    ) -> None:
        self._playback.submit_playback_ack(
            turn_id, played_ms, last_chunk_idx, end_of_turn=end_of_turn
        )

    async def trigger_barge_in(self) -> None:
        self._summary.cancel()
        if self.state in ACTIVE_STATES:
            self._epoch += 1
        await self._cancel_active_turn("barge_in")

    async def _initiate_cancel(self, reason: str) -> list[asyncio.Task[None]]:
        return await self._turns.initiate_cancel(self._playback, self._ctx, reason, self._clock())

    async def _cancel_active_turn(self, reason: str) -> None:
        await self._turns.cancel_active(self._playback, self._ctx, reason, self._clock)

    async def wait_for_turn(self) -> None:
        await self._turns.wait_all()

    async def wait_for_background(self) -> None:
        await self._kv.await_pending()
        await self._summary.await_pending()

    def restore_conversation(
        self, turns: Sequence[Mapping[str, Any]], history_start: int, **kwargs: Any
    ) -> None:
        self._conversation.restore(turns, history_start=history_start, **kwargs)

    def apply_context_summary(self, summary: ContextSummary) -> bool:
        return self._summary.apply_summary_now(summary)

    def apply_trim_fallback(self, history_start: int) -> bool:
        return self._summary.apply_trim_fallback_now(history_start)

    async def rehydrate_kv(
        self, *, before_prefill: Callable[[asyncio.Event], Awaitable[None]] | None = None
    ) -> asyncio.Task[bool]:
        return await self._kv.schedule_background_rebuild(
            "resume_failed", before_prefill=before_prefill
        )

    def _maybe_schedule_summary(self) -> None:
        self._summary.maybe_schedule_idle(
            is_listening=self.state == SessionState.ACTIVE_LISTENING,
            shutting_down=self._shutdown_event.is_set(),
            pending_speech=self._speech.has_pending_speech,
            live_turn_count=len(self._turns.entries),
        )

    async def ensure_kv_synced(self, cancel_event: asyncio.Event | None = None) -> bool:
        await self._kv.await_pending(cancel_event)
        return await self._kv.ensure_synced(cancel_event)

    async def _handle_barge_in(self) -> int | None:
        self._summary.cancel()
        if self.state not in ACTIVE_STATES:
            return None
        if self.state != SessionState.ACTIVE_LISTENING:
            self.state_machine.transition(SessionState.ACTIVE_LISTENING)
        self._epoch += 1
        barge_epoch = self._epoch
        await self._initiate_cancel("barge_in")
        if self._epoch != barge_epoch or self.state not in ACTIVE_STATES:
            return None
        await self._emit_state(True)
        return barge_epoch if self._epoch == barge_epoch and self.state in ACTIVE_STATES else None

    async def _commit_if_stale(self, text: str, epoch: int, timing: Any) -> bool:
        if self.state == SessionState.ENDED:
            return True
        if self._epoch == epoch and self.state in ACTIVE_STATES:
            return False
        await self._conversation.commit_user(
            text, turn_id=self._ctx.turn_id, emit_event=False, timing=timing
        )
        return True

    async def _handle_user_utterance(
        self, text: str, start_assistant: bool, epoch: int, from_flush: bool
    ) -> None:
        self._summary.cancel()
        timing = self._speech.consume_utterance_timing()
        if from_flush:
            if not self._ended_emitted:
                await self._conversation.commit_user(text, turn_id=self._ctx.turn_id, timing=timing)
            return
        if await self._commit_if_stale(text, epoch, timing):
            return
        await self.wait_for_turn()
        if await self._commit_if_stale(text, epoch, timing):
            return
        await self._conversation.commit_user(text, turn_id=self._ctx.turn_id, timing=timing)
        if start_assistant and self.mode.live_turn_taking == "conversational":
            if self._epoch == epoch and self.state in ACTIVE_STATES:
                self._start_turn(text, user_already_committed=True)

    def _handle_speech_start(self) -> None:
        self._summary.cancel()
        self._turns.cancel_if_live(self._opening_cancel, "barge_in", self._clock())

    def _start_turn(
        self,
        user_text: str,
        *,
        user_already_committed: bool,
        options: TurnOptions | None = None,
        is_opening: bool = False,
    ) -> asyncio.Task[None]:
        self._summary.cancel()
        prev_task, cancel = self._turns.latest_task, TurnCancel()
        if is_opening:
            self._opening_cancel = cancel
        task = asyncio.create_task(
            self._runner.execute_turn(
                user_text,
                cancel=cancel,
                epoch=self._epoch,
                prev_task=prev_task,
                user_already_committed=user_already_committed,
                started_while_active=self.state in ACTIVE_STATES,
                options=options,
            )
        )
        self._turns.register(task, cancel)
        return task

    def start_opening_turn(self) -> asyncio.Task[None] | None:
        empty = self._conversation.history_len == 0 and not self._conversation.utterances
        if not self._ctx.can_start_opening(
            opening_started=self._opening_started,
            history_empty=empty,
            has_live_turns=self._turns.has_pending,
            in_speech=self._speech.in_speech,
        ):
            return None
        self._opening_started = True
        opts = TurnOptions(ephemeral_user_message=OPENING_USER_PROMPT, is_opening=True)
        return self._start_turn("", user_already_committed=True, options=opts, is_opening=True)

    def start_evaluation_turn(
        self,
        instruction: str,
        *,
        max_tokens: int | None = None,
        on_delivered: Callable[[], Awaitable[None]] | None = None,
        on_failed: Callable[[], Awaitable[None]] | None = None,
        prompt_messages: list[dict[str, str]] | None = None,
    ) -> asyncio.Task[None] | None:
        cleaned = instruction.strip()
        can_eval = self._ctx.can_start_evaluation(has_live_turns=self._turns.has_pending)
        if not cleaned or not can_eval:
            return None
        opts = TurnOptions(cleaned, max_tokens, on_delivered, on_failed, prompt_messages)
        return self._start_turn("", user_already_committed=True, options=opts)

    def start_assistant_turn(self, user_text: str) -> asyncio.Task[None]:
        return self._start_turn(user_text, user_already_committed=False)

    async def run_assistant_turn(self, user_text: str) -> None:
        await self.start_assistant_turn(user_text)

    async def handle_audio_up(self, pcm_16k: bytes, frame_ms: int = 20) -> None:
        await self._speech.handle_audio_up(pcm_16k, frame_ms)

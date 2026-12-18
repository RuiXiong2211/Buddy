import asyncio
import logging
from collections.abc import Sequence
from typing import Any

from voice_agent.session.conversation import Conversation
from voice_agent.session.kv import KvManager
from voice_agent.session.playback import (
    PlaybackTracker,
    SynthesizedClause,
    TurnCancel,
    truncate_to_played_ms,
)
from voice_agent.session.splitter import ClauseSplitter
from voice_agent.session.state import ACTIVE_STATES, SessionState
from voice_agent.session.turn_context import (
    OPENING_USER_PROMPT,
    TIME_UP_CLOSING_LINE,
    WRAP_UP_INSTRUCTION,
    SendError,
    TurnContext,
    TurnOptions,
    TurnState,
    close_async_iter,
    invoke_send,
    next_item_with_timeout,
    run_with_opening_retry,
)

__all__ = [
    "OPENING_USER_PROMPT",
    "TIME_UP_CLOSING_LINE",
    "WRAP_UP_INSTRUCTION",
    "SendError",
    "TurnContext",
    "TurnRunner",
    "invoke_send",
]

logger = logging.getLogger(__name__)


class TurnRunner:
    def __init__(
        self,
        *,
        conversation: Conversation,
        kv: KvManager,
        playback: PlaybackTracker,
        ctx: TurnContext,
    ) -> None:
        self._conversation, self._kv = conversation, kv
        self._playback, self._ctx = playback, ctx

    def _is_live(self, turn: TurnState) -> bool:
        return not turn.cancel.is_set and self._ctx.get_epoch() == turn.epoch

    def _can_proceed(self, cancel: TurnCancel, epoch: int) -> bool:
        return (
            not cancel.is_set
            and self._ctx.get_epoch() == epoch
            and self._ctx.state_machine.state in ACTIVE_STATES
        )

    async def _send_chunk(self, turn: TurnState, chunk: bytes) -> None:
        if not self._is_live(turn):
            return
        if (
            turn.playhead_end_s is None
            and self._ctx.state_machine.state == SessionState.ACTIVE_THINKING
        ):
            self._ctx.state_machine.transition(SessionState.ACTIVE_SPEAKING)
            await self._ctx.emit_state(False)
            if not self._is_live(turn):
                return
        if not await self._playback.pace_before_send(turn.total_synth_ms, turn.cancel):
            return
        prev_ms = turn.total_synth_ms
        turn.total_synth_bytes += len(chunk)
        new_ms = self._playback.pcm_ms(turn.total_synth_bytes)
        turn.playhead_end_s = self._playback.advance_playhead(turn.playhead_end_s, new_ms - prev_ms)
        frame = self._playback.make_audio_frame(turn.turn_id, turn.chunk_idx, prev_ms, chunk)
        turn.chunk_idx += 1
        turn.total_synth_ms = new_ms
        try:
            await self._ctx.emit_audio_down(frame)
            turn.latency.mark_first_audio_down(self._ctx.clock())
        except SendError:
            turn.cancel.trigger("cancel", self._ctx.clock())
            raise

    async def _emit_agent_partial(self, turn: TurnState, clause: str) -> None:
        spoken = " ".join([*(c.text for c in turn.clauses), clause])
        if spoken == turn.last_partial_text:
            return
        turn.last_partial_text = spoken
        await self._ctx.safe_emit(
            {
                "type": "transcript.partial",
                "turn_id": turn.turn_id,
                "speaker": "agent",
                "text": spoken,
            }
        )

    async def _synthesize_clause(self, clause: str, turn: TurnState) -> None:
        start_bytes, start_ms = turn.total_synth_bytes, turn.total_synth_ms
        voice, speed = self._ctx.mode.tts_voice, self._ctx.mode.tts_speed
        chunk_iter = (
            self._ctx.tts.synthesize(clause, cancel_event=turn.cancel.event)
            if voice is None and speed is None
            else self._ctx.tts.synthesize(
                clause, cancel_event=turn.cancel.event, voice=voice, speed=speed
            )
        )
        wd = self._ctx.watchdogs
        timeout = wd.opening_tts_chunk_timeout_s if turn.is_opening else wd.tts_chunk_timeout_s
        completed = False
        try:
            while self._is_live(turn):
                ok, chunk = await next_item_with_timeout(
                    chunk_iter, timeout, turn, self._ctx, "tts_timeout", "tts_error"
                )
                if not ok:
                    completed = not (turn.cancel.is_set or turn.failure)
                    break
                if not self._is_live(turn):
                    break
                turn.latency.mark_tts_first_audio(self._ctx.clock())
                first_chunk = turn.total_synth_bytes == start_bytes
                await self._send_chunk(turn, chunk)
                if first_chunk and self._is_live(turn):
                    await self._emit_agent_partial(turn, clause)
        except BaseException:
            turn.cancel.trigger("cancel", self._ctx.clock())
            raise
        finally:
            await close_async_iter(chunk_iter)
        if turn.total_synth_bytes > start_bytes:
            turn.clauses.append(SynthesizedClause(clause, start_ms, turn.total_synth_ms, completed))

    async def _synthesize_clauses(self, clauses: Sequence[str], turn: TurnState) -> None:
        if clauses:
            turn.latency.mark_first_clause(self._ctx.clock())
        for clause in clauses:
            if not self._is_live(turn) or turn.failure:
                return
            await self._synthesize_clause(clause, turn)

    async def _stream_and_synthesize(self, turn: TurnState, messages: list[dict[str, str]]) -> None:
        splitter = ClauseSplitter()
        max_tokens = (
            turn.max_tokens if turn.max_tokens is not None else self._ctx.mode.max_live_tokens
        )
        token_iter = self._ctx.llm.stream(
            messages, max_tokens=max_tokens, cancel_event=turn.cancel.event
        )
        first_token = True
        try:
            while self._is_live(turn):
                wd = self._ctx.watchdogs
                ttft = wd.opening_llm_ttft_timeout_s if turn.is_opening else wd.llm_ttft_timeout_s
                timeout = ttft if first_token else wd.llm_token_timeout_s
                ok, token = await next_item_with_timeout(
                    token_iter, timeout, turn, self._ctx, "llm_timeout", "llm_error"
                )
                if not ok or not self._is_live(turn):
                    break
                if first_token:
                    turn.latency.mark_llm_first_token(self._ctx.clock())
                    first_token = False
                await self._synthesize_clauses(splitter.push(token), turn)
                if turn.failure:
                    return
        except BaseException:
            turn.cancel.trigger("cancel", self._ctx.clock())
            raise
        finally:
            await close_async_iter(token_iter)
        if self._is_live(turn) and not turn.failure:
            await self._synthesize_clauses(splitter.flush(), turn)
        if self._is_live(turn) and not turn.failure:
            await self._ctx.poll_timekeeper()
            if self._ctx.time_up_pending and self._is_live(turn):
                await self._synthesize_clause(TIME_UP_CLOSING_LINE, turn)
                turn.spoke_time_up = turn.failure is None and self._is_live(turn)

    async def _fail_turn(self, turn: TurnState, code: str, message: str) -> None:
        turn.failed_emitted = True
        turn.cancel.trigger("cancel", self._ctx.clock())
        self._playback.stop_accepting_early_ack(turn.turn_id)
        if not self._playback.stop_sent_for(turn.turn_id):
            self._playback.mark_stop_sent(turn.turn_id)
            self._ctx.turn_id += 1
            await self._ctx.safe_emit(
                {"type": "tts.stop", "turn_id": turn.turn_id, "reason": "cancel"}
            )
        await self._ctx.safe_emit(
            {"type": "error", "code": code, "message": message, "recoverable": True}
        )
        if turn.on_failed is not None:
            try:
                await turn.on_failed()
            except Exception:
                logger.exception("on_failed callback failed on turn %s", turn.turn_id)
        await self._ctx.return_to_listening()

    async def _commit_completed_turn(self, turn: TurnState, ckpt: Any, ckpt_belief: str) -> None:
        turn.latency.status = "final"
        full_text = " ".join(c.text for c in turn.clauses)
        if turn.carried_wrap_up:
            self._ctx.wrap_up_pending = False
        if turn.spoke_time_up:
            self._ctx.time_up_pending = False
        await self._conversation.commit_agent(
            full_text, turn_id=turn.turn_id, status="final", played_ms=turn.total_synth_ms
        )
        await self._kv.sync_after_turn(ckpt, ckpt_belief, cancel_event=turn.cancel.event)
        if turn.on_delivered is not None:
            try:
                await turn.on_delivered()
            except Exception:
                logger.exception("on_delivered callback failed on turn %s", turn.turn_id)

    async def _commit_interrupted_turn(self, turn: TurnState, ckpt: Any, ckpt_belief: str) -> None:
        turn.latency.status = "interrupted"
        played_ms = await self._playback.resolve_played_ms(
            turn.turn_id, turn.total_synth_ms, turn.playhead_end_s, turn.cancel
        )
        heard_text = truncate_to_played_ms(turn.clauses, played_ms)
        await self._conversation.commit_agent(
            heard_text, turn_id=turn.turn_id, status="interrupted", played_ms=played_ms
        )
        await self._kv.sync_after_turn(ckpt, ckpt_belief, cancel_event=self._ctx.shutdown_event)

    async def _emit_eot_frame(self, turn: TurnState) -> None:
        if not self._is_live(turn):
            return
        frame = self._playback.make_end_of_turn_frame(
            turn.turn_id, turn.chunk_idx, turn.total_synth_ms
        )
        turn.chunk_idx += 1
        await self._ctx.emit_audio_down(frame)

    async def _finish_turn(self, turn: TurnState, ckpt: Any, ckpt_belief: str) -> None:
        if turn.failure is not None:
            code, msg, bg = turn.failure
            await self._fail_turn(turn, code, msg)
            await self._kv.recover_after_failure(ckpt, ckpt_belief, background=bg)
            return
        if self._is_live(turn) and turn.total_synth_bytes > 0:
            playback_completed = await self._playback.wait_for_playback_done(
                turn.turn_id,
                turn.total_synth_ms,
                turn.chunk_idx - 1,
                turn.chunk_idx,
                turn.playhead_end_s,
                turn.cancel,
                lambda: self._emit_eot_frame(turn),
            )
        else:
            playback_completed = self._is_live(turn)
        if playback_completed:
            self._playback.finish_playback(turn.turn_id)
            await self._commit_completed_turn(turn, ckpt, ckpt_belief)
            return
        await self._commit_interrupted_turn(turn, ckpt, ckpt_belief)

    async def _run_turn_body(self, turn: TurnState) -> None:
        ckpt: Any = None
        ckpt_belief: str | None = None
        task_cancelled = False
        try:
            if (
                not self._is_live(turn)
                or self._ctx.state_machine.state != SessionState.ACTIVE_LISTENING
            ):
                return
            self._ctx.state_machine.transition(SessionState.ACTIVE_THINKING)
            await self._ctx.emit_state(False)
            if not self._is_live(turn):
                return
            turn.carried_wrap_up = self._ctx.wrap_up_pending
            instruction = WRAP_UP_INSTRUCTION if turn.carried_wrap_up else None
            ckpt_target = (
                self._conversation.rendered(history_limit=self._conversation.history_len - 1)
                if instruction is not None
                and turn.ephemeral_user_message is None
                and self._conversation.last_role() == "user"
                else None
            )
            try:
                ready, ckpt, ckpt_belief = await self._kv.prepare_checkpoint(
                    cancel_event=turn.cancel.event, target=ckpt_target
                )
            except Exception as exc:
                logger.exception("KV checkpoint preparation failed on turn %s", turn.turn_id)
                await self._fail_turn(turn, "llm_error", str(exc))
                return
            if not ready or ckpt_belief is None:
                return
            messages = (
                list(turn.prompt_messages)
                if turn.prompt_messages is not None
                else self._conversation.build_prompt_messages(
                    wrap_up_instruction=instruction,
                    ephemeral_user_message=turn.ephemeral_user_message,
                )
            )
            self._kv.invalidate()
            await run_with_opening_retry(
                turn=turn,
                ctx=self._ctx,
                kv=self._kv,
                ckpt=ckpt,
                ckpt_belief=ckpt_belief,
                is_live=self._is_live,
                run_attempt=lambda: self._stream_and_synthesize(turn, messages),
            )
            await self._finish_turn(turn, ckpt, ckpt_belief)
        except asyncio.CancelledError:
            task_cancelled = True
            turn.latency.status = "cancelled"
            turn.cancel.trigger("cancel", self._ctx.clock())
            self._kv.invalidate()
            self._playback.cleanup_turn(turn.turn_id)
            self._ctx.transition_to_listening_sync()
            raise
        except Exception as exc:
            code = "send_error" if isinstance(exc, SendError) else "turn_error"
            logger.exception("%s during turn %s", code, turn.turn_id)
            if not turn.failed_emitted:
                await self._fail_turn(turn, code, str(exc))
            if ckpt_belief is not None:
                await self._kv.recover_after_failure(ckpt, ckpt_belief, background=False)
        finally:
            if turn.failed_emitted:
                turn.latency.status = "failed"
            elif turn.latency.status == "unknown" and (
                turn.cancel.is_set or self._ctx.get_epoch() != turn.epoch
            ):
                turn.latency.status = "cancelled"
            if self._ctx.on_turn_latency is not None:
                self._ctx.on_turn_latency(turn.latency)
            self._playback.cleanup_turn(turn.turn_id)
            if not task_cancelled:
                await self._ctx.return_to_listening()
                if turn.latency.status == "final" and self._ctx.on_turn_idle is not None:
                    self._ctx.on_turn_idle()

    async def execute_turn(
        self,
        user_text: str,
        *,
        cancel: TurnCancel,
        epoch: int,
        prev_task: asyncio.Task[None] | None = None,
        user_already_committed: bool = False,
        started_while_active: bool = True,
        options: TurnOptions | None = None,
    ) -> None:
        opts = options or TurnOptions()
        if prev_task is not None and not prev_task.done():
            await asyncio.wait((prev_task,))
        if not started_while_active:
            return
        if not user_already_committed and not self._ctx.is_ended_emitted():
            await self._conversation.commit_user(user_text, turn_id=self._ctx.turn_id)
        if not self._can_proceed(cancel, epoch):
            return
        if not await self._kv.await_pending(cancel.event) or not self._can_proceed(cancel, epoch):
            return
        if self._ctx.before_turn is not None:
            await self._ctx.before_turn()
        if not self._can_proceed(cancel, epoch):
            return
        await self._ctx.poll_timekeeper()
        if not self._can_proceed(cancel, epoch):
            return
        self._ctx.turn_id += 1
        self._playback.begin_turn(self._ctx.turn_id)
        latency = self._ctx.consume_latency(
            self._ctx.turn_id, opening=opts.ephemeral_user_message is not None
        )
        await self._run_turn_body(
            TurnState(
                self._ctx.turn_id,
                epoch,
                cancel,
                [],
                latency,
                ephemeral_user_message=opts.ephemeral_user_message,
                max_tokens=opts.max_tokens,
                on_delivered=opts.on_delivered,
                on_failed=opts.on_failed,
                prompt_messages=opts.prompt_messages,
                is_opening=opts.is_opening,
            )
        )

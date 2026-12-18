import asyncio
import contextlib
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field

from voice_agent.protocol.codec import FLAG_24KHZ, FLAG_END_OF_TURN, MSG_AUDIO_DOWN, AudioFrame
from voice_agent.session.conversation import Utterance as Utterance
from voice_agent.session.pacer import AudioPacer, should_pace_tts

DEFAULT_MS_PER_WORD = 300


@dataclass(frozen=True, slots=True)
class WatchdogConfig:
    llm_ttft_timeout_s: float = 5.0
    llm_token_timeout_s: float = 3.0
    tts_chunk_timeout_s: float = 5.0
    opening_llm_ttft_timeout_s: float = 30.0
    opening_tts_chunk_timeout_s: float = 15.0
    playback_ack_timeout_s: float = 0.3
    playback_end_slack_s: float = 1.0
    pace_audio: bool | None = None


@dataclass(frozen=True, slots=True)
class SynthesizedClause:
    text: str
    start_ms: int
    end_ms: int
    completed: bool = True

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(slots=True)
class TurnCancel:
    event: asyncio.Event = field(default_factory=asyncio.Event)
    reason: str | None = None
    sent_s: float | None = None

    @property
    def is_set(self) -> bool:
        return self.event.is_set()

    def trigger(self, reason: str, sent_s: float) -> bool:
        if self.event.is_set():
            return False
        self.reason = reason
        self.sent_s = sent_s
        self.event.set()
        return True


def _observed_ms_per_word(clauses: Sequence[SynthesizedClause]) -> float:
    total_ms = 0
    total_words = 0
    for clause in clauses:
        if clause.completed and clause.duration_ms > 0:
            words = len(clause.text.split())
            if words > 0:
                total_ms += clause.duration_ms
                total_words += words
    if total_words > 0:
        return total_ms / total_words
    return float(DEFAULT_MS_PER_WORD)


def truncate_to_played_ms(clauses: Sequence[SynthesizedClause], played_ms: int) -> str:
    if played_ms <= 0 or not clauses:
        return ""
    ms_per_word = _observed_ms_per_word(clauses)
    parts: list[str] = []
    for clause in clauses:
        if clause.completed and played_ms >= clause.end_ms:
            parts.append(clause.text)
            continue
        heard_ms = min(played_ms, clause.end_ms) - clause.start_ms
        if heard_ms > 0 and clause.duration_ms > 0:
            words = clause.text.split()
            if words:
                if clause.completed:
                    full_ms = float(clause.duration_ms)
                else:
                    full_ms = max(float(clause.duration_ms), len(words) * ms_per_word)
                ratio = heard_ms / full_ms
                keep = max(1, min(len(words), int(round(ratio * len(words)))))
                parts.append(" ".join(words[:keep]))
        break
    return " ".join(parts)


class PlaybackTracker:
    def __init__(
        self,
        *,
        clock: Callable[[], float],
        watchdogs: WatchdogConfig,
        tts_sample_rate: int = 24000,
        pace_audio: bool | None = None,
        tts: object | None = None,
    ) -> None:
        self._clock = clock
        self._watchdogs = watchdogs
        self._tts_sample_rate = tts_sample_rate
        enabled = (
            should_pace_tts(tts, watchdogs.pace_audio)
            if pace_audio is None and tts is not None
            else bool(pace_audio)
        )
        self._pacer = AudioPacer(clock=clock, enabled=enabled)
        self._active_turn_id: int | None = None
        self._accepting_early_ack_turn_id: int | None = None
        self._stop_sent_turns: set[int] = set()
        self._ack_waiters: dict[int, asyncio.Future[int]] = {}
        self._done_waiters: dict[int, asyncio.Future[int]] = {}
        self._done_meta: dict[int, tuple[int, int, int]] = {}
        self._early_done: dict[int, int] = {}

    @property
    def active_turn_id(self) -> int | None:
        return self._active_turn_id

    def pcm_ms(self, pcm_bytes: int) -> int:
        return (pcm_bytes * 1000) // (self._tts_sample_rate * 2)

    def audio_down_flags(self, *, end_of_turn: bool = False) -> int:
        flags = FLAG_24KHZ if self._tts_sample_rate == 24000 else 0
        if end_of_turn:
            flags |= FLAG_END_OF_TURN
        return flags

    def make_audio_frame(self, turn_id: int, seq: int, ts_ms: int, pcm: bytes) -> AudioFrame:
        return AudioFrame(
            msg_type=MSG_AUDIO_DOWN,
            flags=self.audio_down_flags(),
            seq=seq,
            turn_id=turn_id,
            ts_ms=ts_ms,
            pcm=pcm,
        )

    def make_end_of_turn_frame(self, turn_id: int, seq: int, ts_ms: int) -> AudioFrame:
        return AudioFrame(
            msg_type=MSG_AUDIO_DOWN,
            flags=self.audio_down_flags(end_of_turn=True),
            seq=seq,
            turn_id=turn_id,
            ts_ms=ts_ms,
            pcm=b"",
        )

    def begin_turn(self, turn_id: int) -> None:
        self._active_turn_id = turn_id
        self._accepting_early_ack_turn_id = turn_id
        self._pacer.reset()

    async def pace_before_send(self, sent_ms: int, cancel: TurnCancel) -> bool:
        return await self._pacer.wait_for_send(sent_ms, cancel.event)

    def finish_playback(self, turn_id: int) -> None:
        if self._accepting_early_ack_turn_id == turn_id:
            self._accepting_early_ack_turn_id = None
        if self._active_turn_id == turn_id:
            self._active_turn_id = None

    def stop_sent_for(self, turn_id: int) -> bool:
        return turn_id in self._stop_sent_turns

    def mark_stop_sent(self, turn_id: int) -> None:
        self._stop_sent_turns.add(turn_id)

    def stop_accepting_early_ack(self, turn_id: int | None = None) -> None:
        if turn_id is None or self._accepting_early_ack_turn_id == turn_id:
            self._accepting_early_ack_turn_id = None

    def prepare_ack_waiter(self, turn_id: int) -> None:
        if turn_id not in self._ack_waiters:
            self._ack_waiters[turn_id] = asyncio.get_running_loop().create_future()

    def cleanup_turn(self, turn_id: int) -> None:
        self._ack_waiters.pop(turn_id, None)
        self._done_waiters.pop(turn_id, None)
        self._done_meta.pop(turn_id, None)
        self._early_done.pop(turn_id, None)
        self._stop_sent_turns.discard(turn_id)
        self.finish_playback(turn_id)

    def _is_done_ack(
        self,
        turn_id: int,
        played_ms: int,
        last_chunk_idx: int | None,
        end_of_turn: bool,
    ) -> bool:
        if end_of_turn:
            return True
        meta = self._done_meta.get(turn_id)
        if meta is None:
            return False
        total_synth_ms, last_audio_seq, eot_seq = meta
        if total_synth_ms > 0 and played_ms >= total_synth_ms:
            return True
        return last_chunk_idx is not None and last_chunk_idx in (last_audio_seq, eot_seq)

    def submit_playback_ack(
        self,
        turn_id: int,
        played_ms: int,
        last_chunk_idx: int | None = None,
        *,
        end_of_turn: bool = False,
    ) -> None:
        if turn_id == self._active_turn_id:
            self._pacer.note_ack(played_ms)
        waiter = self._ack_waiters.get(turn_id)
        if waiter is not None and not waiter.done():
            waiter.set_result(played_ms)
            return
        done_fut = self._done_waiters.get(turn_id)
        if done_fut is not None:
            if not done_fut.done() and self._is_done_ack(
                turn_id, played_ms, last_chunk_idx, end_of_turn
            ):
                done_fut.set_result(played_ms)
                self.finish_playback(turn_id)
            return
        if (
            end_of_turn
            and self._active_turn_id == turn_id
            and self._accepting_early_ack_turn_id == turn_id
        ):
            self._early_done[turn_id] = played_ms

    def advance_playhead(self, playhead_end_s: float | None, delta_ms: int) -> float:
        now = self._clock()
        base = now if playhead_end_s is None else max(playhead_end_s, now)
        return base + (delta_ms / 1000.0)

    async def wait_for_playback_done(
        self,
        turn_id: int,
        total_synth_ms: int,
        last_audio_seq: int,
        eot_seq: int,
        playhead_end_s: float | None,
        cancel: TurnCancel,
        emit_eot: Callable[[], Awaitable[None]],
    ) -> bool:
        loop = asyncio.get_running_loop()
        done_fut: asyncio.Future[int] = loop.create_future()
        early_played = self._early_done.pop(turn_id, None)
        if early_played is not None:
            done_fut.set_result(early_played)
        self.stop_accepting_early_ack(turn_id)
        self._done_meta[turn_id] = (total_synth_ms, last_audio_seq, eot_seq)
        self._done_waiters[turn_id] = done_fut
        try:
            await emit_eot()
            if done_fut.done():
                self.finish_playback(turn_id)
                return True
            if cancel.is_set:
                return False
            await self._await_playback_window(playhead_end_s, cancel, done_fut, loop)
            if done_fut.done() or not cancel.is_set:
                self.finish_playback(turn_id)
                return True
            return False
        finally:
            self._done_waiters.pop(turn_id, None)
            self._done_meta.pop(turn_id, None)

    async def _await_playback_window(
        self,
        playhead_end_s: float | None,
        cancel: TurnCancel,
        done_fut: asyncio.Future[int],
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        base_end = playhead_end_s if playhead_end_s is not None else self._clock()
        deadline_clock = base_end + self._watchdogs.playback_end_slack_s
        remaining_s = max(0.0, deadline_clock - self._clock())
        if remaining_s <= 0.0:
            return
        cancel_task = asyncio.create_task(cancel.event.wait())
        try:
            if self._clock is time.monotonic:
                await asyncio.wait(
                    (done_fut, cancel_task),
                    timeout=remaining_s,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                return
            loop_deadline = loop.time() + remaining_s
            while not done_fut.done() and not cancel.is_set:
                rem = min(deadline_clock - self._clock(), loop_deadline - loop.time())
                if rem <= 0.0:
                    return
                await asyncio.wait(
                    (done_fut, cancel_task),
                    timeout=min(rem, 0.01),
                    return_when=asyncio.FIRST_COMPLETED,
                )
        finally:
            if not cancel_task.done():
                cancel_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await cancel_task

    async def resolve_played_ms(
        self,
        turn_id: int,
        total_synth_ms: int,
        playhead_end_s: float | None,
        cancel: TurnCancel,
    ) -> int:
        if playhead_end_s is None or total_synth_ms <= 0:
            self._ack_waiters.pop(turn_id, None)
            return 0
        if cancel.reason != "disconnect":
            waiter = self._ack_waiters.get(turn_id)
            if waiter is None:
                waiter = asyncio.get_running_loop().create_future()
                self._ack_waiters[turn_id] = waiter
            try:
                ack_ms = await asyncio.wait_for(
                    waiter,
                    timeout=self._watchdogs.playback_ack_timeout_s,
                )
                return max(0, min(ack_ms, total_synth_ms))
            except TimeoutError:
                pass
            finally:
                self._ack_waiters.pop(turn_id, None)
        end_s = cancel.sent_s if cancel.sent_s is not None else self._clock()
        remaining_ms = max(0, int(round((playhead_end_s - end_s) * 1000)))
        return max(0, min(total_synth_ms, total_synth_ms - remaining_ms))

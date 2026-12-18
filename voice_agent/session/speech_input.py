import logging
from collections.abc import Awaitable, Callable

from voice_agent.models.filler import normalize_filled_pauses
from voice_agent.models.protocols import VAD, FinalSTT, StreamingSTT
from voice_agent.session.conversation import UtteranceTiming
from voice_agent.session.echo_guard import EchoGuard
from voice_agent.session.state import ACTIVE_STATES, SessionState
from voice_agent.session.turn_runner import TurnContext

logger = logging.getLogger(__name__)

VAD_WINDOW_SAMPLES = 512
VAD_WINDOW_BYTES = VAD_WINDOW_SAMPLES * 2
VAD_WINDOW_MS = 32
BYTES_PER_MS = 32


def _normalize_window_times(frames: list[tuple[bytes, int]]) -> list[tuple[bytes, int]]:
    if len(frames) <= 1:
        return frames
    first_ms = frames[0][1]
    last_ms = frames[-1][1]
    if first_ms != last_ms or last_ms <= 0:
        return frames
    count = len(frames)
    return [
        (pcm, max(0, last_ms - (count - 1 - idx) * VAD_WINDOW_MS))
        for idx, (pcm, _) in enumerate(frames)
    ]


class SpeechInput:
    def __init__(
        self,
        *,
        ctx: TurnContext,
        vad: VAD,
        streaming_stt: StreamingSTT,
        final_stt: FinalSTT,
        echo_guard: EchoGuard,
        get_elapsed_ms: Callable[[], int],
        on_barge_in: Callable[[], Awaitable[int | None]],
        on_utterance: Callable[[str, bool, int, bool], Awaitable[None]],
        on_speech_start: Callable[[], None] | None = None,
    ) -> None:
        self._ctx = ctx
        self._mode = ctx.mode
        self._vad = vad
        self._streaming_stt = streaming_stt
        self._final_stt = final_stt
        self._echo_guard = echo_guard
        self._get_state = lambda: ctx.state_machine.state
        self._get_epoch = ctx.get_epoch
        self._get_turn_id = lambda: ctx.turn_id
        self._get_elapsed_ms = get_elapsed_ms
        self._poll_timekeeper = ctx.poll_timekeeper
        self._safe_emit = ctx.safe_emit
        self._on_barge_in = on_barge_in
        self._on_utterance = on_utterance
        self._on_speech_start = on_speech_start

        self.received_user_pcm: list[bytes] = []
        self.last_utterance_ms = 0
        self.last_utterance_timing: UtteranceTiming | None = None
        self._in_speech = False
        self._stt_dirty = False
        self._silence_ms = 0
        self._utterance_start_ms: int | None = None
        self._utterance_end_ms: int | None = None
        self._last_partial_text: str | None = None
        self._vad_buf = bytearray()
        self._onset_buf: list[tuple[bytes, int]] = []
        self._utterance_pcm: list[bytes] = []
        self._barge_in_buf: list[tuple[bytes, int]] = []

    def consume_utterance_timing(self) -> UtteranceTiming | None:
        timing = self.last_utterance_timing
        self.last_utterance_timing = None
        return timing

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def has_pending_speech(self) -> bool:
        return self._in_speech or bool(self._onset_buf) or bool(self._barge_in_buf)

    async def _reset_streaming_stt_safe(self) -> None:
        if not self._stt_dirty:
            return
        try:
            await self._streaming_stt.reset()
            self._stt_dirty = False
        except Exception:
            logger.exception("failed to reset streaming_stt")

    async def _emit_partial(self, text: str) -> None:
        if text == self._last_partial_text:
            return
        self._last_partial_text = text
        await self._safe_emit(
            {
                "type": "transcript.partial",
                "turn_id": self._get_turn_id(),
                "speaker": "user",
                "text": text,
            }
        )

    async def handle_audio_up(self, pcm_16k: bytes, frame_ms: int = 20) -> None:
        del frame_ms
        if self._get_state() not in ACTIVE_STATES:
            return
        self.received_user_pcm.append(pcm_16k)
        self._vad_buf.extend(pcm_16k)
        windows: list[bytes] = []
        while len(self._vad_buf) >= VAD_WINDOW_BYTES:
            windows.append(bytes(self._vad_buf[:VAD_WINDOW_BYTES]))
            del self._vad_buf[:VAD_WINDOW_BYTES]
        if not windows:
            return
        base_ms = self._get_elapsed_ms()
        count = len(windows)
        for idx, window in enumerate(windows):
            window_ms = max(0, base_ms - (count - 1 - idx) * VAD_WINDOW_MS)
            try:
                await self._process_vad_window(window, window_ms)
            except Exception as exc:
                logger.exception("STT processing failed in handle_audio_up")
                self.reset_buffers()
                await self._reset_streaming_stt_safe()
                if self._get_state() != SessionState.ENDED:
                    await self._safe_emit(
                        {
                            "type": "error",
                            "code": "stt_error",
                            "message": str(exc),
                            "recoverable": True,
                        }
                    )
                return

    async def _process_vad_window(self, window: bytes, window_ms: int) -> None:
        state = self._get_state()
        if state not in ACTIVE_STATES:
            return
        epoch = self._get_epoch()
        prob = self._vad.speech_probability(window)
        agent_speaking = state == SessionState.ACTIVE_SPEAKING
        confirmed = self._echo_guard.update(prob, VAD_WINDOW_MS, agent_speaking=agent_speaking)

        if state in (SessionState.ACTIVE_THINKING, SessionState.ACTIVE_SPEAKING):
            if self._echo_guard.sustained_ms > 0:
                self._barge_in_buf.append((window, window_ms))
            else:
                self._barge_in_buf.clear()
                self._onset_buf.clear()
            if confirmed:
                buffered = [*self._onset_buf, *self._barge_in_buf]
                self._onset_buf.clear()
                self._barge_in_buf.clear()
                barge_epoch = await self._on_barge_in()
                if barge_epoch is not None and self._get_epoch() == barge_epoch:
                    await self._begin_speech_from_buffer(buffered, epoch=barge_epoch)
            return

        await self._poll_timekeeper()
        if self._get_epoch() != epoch or self._get_state() not in ACTIVE_STATES:
            return

        if self._barge_in_buf:
            if not self._in_speech:
                self._onset_buf.extend(self._barge_in_buf)
            self._barge_in_buf.clear()

        if not self._in_speech:
            if prob >= self._echo_guard.threshold:
                self._silence_ms = 0
                self._onset_buf.append((window, window_ms))
                if confirmed:
                    buffered = list(self._onset_buf)
                    self._onset_buf.clear()
                    await self._begin_speech_from_buffer(buffered, epoch=epoch)
                return
            self._onset_buf.clear()
            return

        self._utterance_pcm.append(window)
        self._stt_dirty = True
        partial = await self._streaming_stt.feed(window, window_ms)
        if self._get_epoch() != epoch or self._get_state() not in ACTIVE_STATES:
            return
        await self._emit_partial(partial.text)
        if self._get_epoch() != epoch or self._get_state() not in ACTIVE_STATES:
            return

        if prob >= self._echo_guard.threshold:
            self._silence_ms = 0
            self._utterance_end_ms = max(self._utterance_end_ms or 0, window_ms + VAD_WINDOW_MS)
            return

        self._silence_ms += VAD_WINDOW_MS
        if self._silence_ms >= self._mode.vad_hangover_ms:
            await self._finalize_user_utterance(start_assistant=True, epoch=epoch, from_flush=False)

    async def _begin_speech_from_buffer(
        self, frames: list[tuple[bytes, int]], *, epoch: int
    ) -> None:
        if self._get_epoch() != epoch or self._get_state() not in ACTIVE_STATES:
            return
        self._in_speech = True
        self._silence_ms = 0
        self._last_partial_text = None
        if self._on_speech_start is not None:
            self._on_speech_start()
        self._utterance_pcm.extend(frame for frame, _ in frames)
        if frames:
            self._utterance_start_ms = frames[0][1]
            self._utterance_end_ms = max(frames[0][1], frames[-1][1]) + VAD_WINDOW_MS
        for frame, win_ms in _normalize_window_times(frames):
            if self._get_epoch() != epoch or self._get_state() not in ACTIVE_STATES:
                return
            self._stt_dirty = True
            partial = await self._streaming_stt.feed(frame, win_ms)
            if self._get_epoch() != epoch or self._get_state() not in ACTIVE_STATES:
                return
            await self._emit_partial(partial.text)

    def reset_buffers(self) -> None:
        self._in_speech = False
        self._silence_ms = 0
        self._utterance_start_ms = None
        self._utterance_end_ms = None
        self._last_partial_text = None
        self._utterance_pcm.clear()
        self._onset_buf.clear()
        self._barge_in_buf.clear()
        self._vad_buf.clear()
        self._vad.reset()
        self._echo_guard.reset()

    async def flush(self) -> None:
        if not self._in_speech and not self._utterance_pcm:
            self.reset_buffers()
            await self._reset_streaming_stt_safe()
            return
        epoch = self._get_epoch()
        try:
            await self._finalize_user_utterance(start_assistant=False, epoch=epoch, from_flush=True)
        except Exception:
            logger.exception("failed to flush pending speech utterance")
            self.reset_buffers()
            await self._reset_streaming_stt_safe()

    async def _finalize_user_utterance(
        self, *, start_assistant: bool, epoch: int, from_flush: bool
    ) -> None:
        eos_s = None if from_flush else self._ctx.clock()
        start_ms = self._utterance_start_ms
        end_ms = self._utterance_end_ms
        audio = b"".join(self._utterance_pcm)
        self.last_utterance_ms = len(audio) // BYTES_PER_MS
        self.reset_buffers()
        try:
            stream_partial = await self._streaming_stt.finalize()
        finally:
            await self._reset_streaming_stt_safe()
        raw_text = await self._final_stt.transcribe(audio, hotwords=self._mode.hotwords)
        stt_done_s = None if from_flush else self._ctx.clock()
        text = normalize_filled_pauses(raw_text).strip()
        if not text and stream_partial.text.strip():
            logger.warning("final STT returned empty; falling back to streaming transcript")
            text = normalize_filled_pauses(stream_partial.text).strip()
        if not text:
            return
        if start_ms is not None and end_ms is not None and end_ms < start_ms:
            end_ms = start_ms
        self.last_utterance_timing = UtteranceTiming(
            at_ms=start_ms,
            end_ms=end_ms,
            word_timings=stream_partial.word_timings,
        )
        if not from_flush:
            self._ctx.pending_end_of_speech_s = eos_s
            self._ctx.pending_final_stt_done_s = stt_done_s
        await self._on_utterance(text, start_assistant, epoch, from_flush)

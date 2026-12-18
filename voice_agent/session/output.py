import logging
from collections.abc import Callable
from typing import Any

from voice_agent.protocol.codec import AudioFrame
from voice_agent.session.turn_context import AudioCallback, EventCallback, SendError, invoke_send

logger = logging.getLogger(__name__)


class SessionOutput:
    def __init__(
        self,
        *,
        on_event: EventCallback | None,
        on_audio_down: AudioCallback | None,
        is_ended_emitted: Callable[[], bool],
    ) -> None:
        self._on_event = on_event
        self._on_audio_down = on_audio_down
        self._is_ended_emitted = is_ended_emitted
        self.events: list[dict[str, Any]] = []
        self.audio_down: list[AudioFrame] = []

    async def emit(self, event: dict[str, Any], *, safe: bool = False) -> None:
        if self._is_ended_emitted():
            return
        self.events.append(event)
        try:
            await invoke_send(self._on_event, event)
        except SendError:
            if not safe:
                raise
            logger.exception("failed to emit event %s", event.get("type"))

    async def safe_emit(self, event: dict[str, Any]) -> None:
        await self.emit(event, safe=True)

    async def emit_audio_down(self, frame: AudioFrame) -> None:
        if self._is_ended_emitted():
            return
        self.audio_down.append(frame)
        await invoke_send(self._on_audio_down, frame)


def build_turn_context(controller: Any, *, on_turn_latency: Any) -> Any:
    from voice_agent.session.turn_context import TurnContext

    return TurnContext(
        controller.mode,
        controller.llm,
        controller.tts,
        controller.state_machine,
        controller.watchdogs,
        controller._clock,
        lambda: controller._epoch,
        lambda: controller._ended_emitted,
        controller._shutdown_event,
        controller._out.safe_emit,
        controller._emit_state,
        controller._out.emit_audio_down,
        lambda: controller._ctx.poll_signals(controller.timekeeper),
        on_turn_latency=on_turn_latency,
        before_turn=controller._apply_pending_summary,
        on_turn_idle=controller._maybe_schedule_summary,
    )


def build_speech_input(controller: Any) -> Any:
    from voice_agent.session.speech_input import SpeechInput

    return SpeechInput(
        ctx=controller._ctx,
        vad=controller.vad,
        streaming_stt=controller.streaming_stt,
        final_stt=controller.final_stt,
        echo_guard=controller.echo_guard,
        get_elapsed_ms=lambda: controller.timekeeper.elapsed_ms,
        on_barge_in=controller._handle_barge_in,
        on_utterance=controller._handle_user_utterance,
        on_speech_start=controller._handle_speech_start,
    )

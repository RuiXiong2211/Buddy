import asyncio
import threading
import time
from typing import Any

import pytest

from voice_agent.config import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.fakes import (
    FakeFinalSTT,
    FakeLLM,
    FakeStreamingSTT,
    FakeTTS,
    FakeVAD,
)
from voice_agent.protocol.codec import AudioFrame
from voice_agent.session.controller import (
    TIME_UP_CLOSING_LINE,
    WRAP_UP_INSTRUCTION,
    TurnController,
    WatchdogConfig,
    render_history,
)
from voice_agent.session.state import SessionState
from voice_agent.session.timekeeper import Timekeeper

pytestmark = pytest.mark.unit


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def pcm_20ms() -> bytes:
    return b"\x00" * 640


def make_protocol_auto_ack(controller_ref: list[TurnController]):
    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            controller_ref[0].submit_playback_ack(
                frame.turn_id,
                played_ms=frame.ts_ms,
                last_chunk_idx=frame.seq,
            )

    return on_audio_down


async def test_f01_pause_flushed_user_speech_reaches_history_and_next_llm_prompt():
    mode = load_modes()["system_design"]
    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 6 + [0.9] * 5 + [0.1] * 24)
        final_stt = FakeFinalSTT(worker, transcripts=("Before pause.", "After resume."))
        llm = FakeLLM(worker, responses=("Reply.",))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("before", "pause", "after", "resume")),
            final_stt=final_stt,
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_protocol_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        for _ in range(10):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.pause()
        assert {"role": "user", "content": "Before pause."} in ctrl.history

        await ctrl.resume()
        for _ in range(47):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.wait_for_turn()

    assert any("Before pause." in m["content"] for m in llm.calls[0])
    assert ctrl.history == [
        {"role": "user", "content": "Before pause."},
        {"role": "user", "content": "After resume."},
        {"role": "assistant", "content": "Reply."},
    ]
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_f01_failed_llm_and_tts_turns_keep_user_message_in_history_and_kv():
    mode = load_modes()["system_design"]

    class FailStreamOnceLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs: Any) -> None:
            super().__init__(worker, **kwargs)
            self.fail_stream_once = True

        def _emit_token_sync(self, token, delay_s, cancel_event):
            if self.fail_stream_once:
                self.fail_stream_once = False
                raise RuntimeError("llm transient")
            return super()._emit_token_sync(token, delay_s, cancel_event)

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4 + [0.1] * 22 + [0.9] * 4 + [0.1] * 22)
        final_stt = FakeFinalSTT(worker, transcripts=("First point.", "Second point."))
        llm = FailStreamOnceLLM(worker, responses=("Never.", "Spoken."))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=1)
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=final_stt,
            llm=llm,
            tts=tts,
            clock=FakeClock(),
        )
        await ctrl.start()
        for _ in range(42):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.wait_for_turn()

        assert ctrl.history == [{"role": "user", "content": "First point."}]
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)

        tts.fail_with = RuntimeError("tts transient")
        for _ in range(42):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.wait_for_turn()

        assert ctrl.history == [
            {"role": "user", "content": "First point."},
            {"role": "user", "content": "Second point."},
        ]
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_f02_task_cancelled_error_mid_speaking_repairs_kv_on_next_turn():
    mode = load_modes()["system_design"]
    speaking = asyncio.Event()
    chunk_gate = threading.Event()

    class GatedTTS(FakeTTS):
        def __init__(self, worker: GpuWorker) -> None:
            super().__init__(worker, chunk_ms=20, chunks_per_word=5)
            self.block_second = True
            self._count = 0

        def _synth_chunk_sync(self, cancel_event: asyncio.Event) -> bytes | None:
            self._count += 1
            if self.block_second and self._count == 2:
                chunk_gate.wait(timeout=2.0)
            return super()._synth_chunk_sync(cancel_event)

    def on_event(ev: dict[str, Any]) -> None:
        if ev["type"] == "session.state" and ev["state"] == "active_speaking":
            speaking.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Corrupting tokens here.", "Turn two reply."))
        tts = GatedTTS(worker)
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            on_event=on_event,
            on_audio_down=make_protocol_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        t1 = ctrl.start_assistant_turn("Turn 1")
        await asyncio.wait_for(speaking.wait(), timeout=2.0)
        t1.cancel()
        chunk_gate.set()
        with pytest.raises(asyncio.CancelledError):
            await t1
        tts.block_second = False
        await ctrl.run_assistant_turn("Turn 2")

    actual = "".join(llm.kv_state)
    assert "Corrupting" not in actual
    assert actual == render_history(mode.system_prompt, ctrl.history)


async def test_f02_post_turn_prefill_failure_repairs_kv():
    mode = load_modes()["system_design"]

    class FailSecondPrefillLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs: Any) -> None:
            super().__init__(worker, **kwargs)
            self.prefill_calls = 0

        def _prefill_sync(self, text: str, cancel_event: asyncio.Event | None) -> None:
            self.prefill_calls += 1
            if self.prefill_calls == 2:
                self.kv_state.append("PARTIAL_GARBAGE")
                raise RuntimeError("prefill failed")
            super()._prefill_sync(text, cancel_event)

    with GpuWorker() as worker:
        llm = FailSecondPrefillLLM(worker, responses=("Answer one.",))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_protocol_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        await ctrl.run_assistant_turn("Question one.")

    actual = "".join(llm.kv_state)
    assert "PARTIAL_GARBAGE" not in actual
    assert actual == render_history(mode.system_prompt, ctrl.history)


async def test_f02_cancel_during_rebuild_after_failed_restore_repairs_kv_without_bogus_stop():
    mode = load_modes()["system_design"]
    rebuild_started = asyncio.Event()
    loop = asyncio.get_running_loop()

    class FailRestoreThenSlowRebuildLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs: Any) -> None:
            super().__init__(worker, **kwargs)
            self.fail_next_restore = False
            self.slow_rebuild = False

        def _restore_sync(self, checkpoint: Any) -> None:
            if self.fail_next_restore:
                self.fail_next_restore = False
                self.slow_rebuild = True
                raise RuntimeError("restore boom")
            super()._restore_sync(checkpoint)

        def _prefill_sync(self, text: str, cancel_event: asyncio.Event | None) -> None:
            if self.slow_rebuild:
                self.slow_rebuild = False
                loop.call_soon_threadsafe(rebuild_started.set)
                self.prefill_delay_s = 1.0
            super()._prefill_sync(text, cancel_event)

    with GpuWorker() as worker:
        llm = FailRestoreThenSlowRebuildLLM(worker, responses=("One.", "Two.", "Three."))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_protocol_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        await ctrl.run_assistant_turn("User 1")
        llm.fail_next_restore = True
        t2 = ctrl.start_assistant_turn("User 2")
        await asyncio.wait_for(rebuild_started.wait(), timeout=2.0)
        await ctrl.pause()
        await asyncio.wait_for(t2, timeout=2.0)

        stops = [e for e in ctrl.events if e["type"] == "tts.stop"]
        assert stops == []

        llm.prefill_delay_s = 0.0
        await ctrl.ensure_kv_synced()
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_f02_failed_restore_on_failed_turn_rebuilds_kv_in_background():
    mode = load_modes()["system_design"]

    class FailRestoreLLM(FakeLLM):
        def _restore_sync(self, checkpoint: Any) -> None:
            raise RuntimeError("restore boom")

    with GpuWorker() as worker:
        llm = FailRestoreLLM(worker, responses=("Garbage tokens.",))
        tts = FakeTTS(worker, fail_with=RuntimeError("tts boom"))
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
        )
        await ctrl.start()
        await ctrl.run_assistant_turn("Trigger failure.")
        await asyncio.wait_for(ctrl.wait_for_background(), timeout=2.0)

    actual = "".join(llm.kv_state)
    assert "Garbage tokens." not in actual
    assert actual == render_history(mode.system_prompt, ctrl.history)


async def test_f02_cancel_during_initial_prefill_repairs_kv_on_ensure_synced():
    mode = load_modes()["system_design"]
    prefill_started = asyncio.Event()
    loop = asyncio.get_running_loop()

    class SlowInitLLM(FakeLLM):
        def _prefill_sync(self, text: str, cancel_event: asyncio.Event | None) -> None:
            loop.call_soon_threadsafe(prefill_started.set)
            super()._prefill_sync(text, cancel_event)

    with GpuWorker() as worker:
        llm = SlowInitLLM(worker, responses=("Never.",), prefill_delay_s=2.0)
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker),
            clock=FakeClock(),
        )
        await ctrl.start()
        t = ctrl.start_assistant_turn("Hello.")
        await asyncio.wait_for(prefill_started.wait(), timeout=2.0)
        await asyncio.wait_for(ctrl.pause(), timeout=0.5)
        await asyncio.wait_for(t, timeout=0.5)

        assert ctrl.history == [{"role": "user", "content": "Hello."}]
        llm.prefill_delay_s = 0.0
        if hasattr(ctrl, "ensure_kv_synced"):
            assert ctrl.kv_belief is None
            await ctrl.ensure_kv_synced()
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_f03_streaming_stt_receives_all_voiced_unvoiced_and_hangover_windows():
    mode = load_modes()["system_design"]
    fed_windows: list[bytes] = []

    class RecordingStreamingSTT(FakeStreamingSTT):
        async def feed(self, pcm_16k: bytes, session_ms: int):
            fed_windows.append(pcm_16k)
            return await super().feed(pcm_16k, session_ms)

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4 + [0.1] * 3 + [0.9] * 2 + [0.1] * 22)
        stt = RecordingStreamingSTT(worker, words=("a", "b", "c", "d", "e", "f"))
        final_stt = FakeFinalSTT(worker, transcripts=("Test.",))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=stt,
            final_stt=final_stt,
            llm=FakeLLM(worker),
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_protocol_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        for i in range(50):
            await ctrl.handle_audio_up(bytes([i % 256]) * 640)
        await ctrl.wait_for_turn()

    assert len(fed_windows) == 31
    assert b"".join(fed_windows) == final_stt.calls[0][0]


async def test_f03_barge_in_buf_carries_into_onset_when_agent_finishes_naturally():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    eot_seen = asyncio.Event()
    eot_frames: list[AudioFrame] = []

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            eot_frames.append(frame)
            eot_seen.set()

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 7 + [0.1] * 12)
        final_stt = FakeFinalSTT(worker, transcripts=("User reply.",))
        llm = FakeLLM(worker, responses=("Agent done.", "Next."))
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=tuple(f"w{i}" for i in range(10))),
            final_stt=final_stt,
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=50),
            clock=clock,
            on_audio_down=on_audio_down,
        )
        await ctrl.start()
        t1 = ctrl.start_assistant_turn("Hi.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)

        for _ in range(8):
            await ctrl.handle_audio_up(pcm_20ms())
        assert ctrl.state == SessionState.ACTIVE_SPEAKING

        ctrl.submit_playback_ack(
            eot_frames[0].turn_id,
            played_ms=eot_frames[0].ts_ms,
            last_chunk_idx=eot_frames[0].seq,
            end_of_turn=True,
        )
        await asyncio.wait_for(t1, timeout=2.0)
        assert ctrl.state == SessionState.ACTIVE_LISTENING

        for _ in range(23):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.pause()

    assert len(final_stt.calls[0][0]) // 1024 == 19


async def test_f04_pause_with_queued_second_turn_cancels_first_turn_promptly():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    speaking = asyncio.Event()

    def on_event(ev: dict[str, Any]) -> None:
        if ev["type"] == "session.state" and ev["state"] == "active_speaking":
            speaking.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("One two three four five.", "Second reply."))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=20, chunk_delay_s=0.0)
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.05, playback_end_slack_s=10.0),
            on_event=on_event,
        )
        await ctrl.start()
        t1 = ctrl.start_assistant_turn("Turn one")
        await asyncio.wait_for(speaking.wait(), timeout=2.0)
        t2 = ctrl.start_assistant_turn("Turn two")
        await asyncio.sleep(0)

        await asyncio.wait_for(ctrl.pause(), timeout=0.5)
        assert t1.done()
        assert t2.done()
        assert ctrl.state == SessionState.PAUSED

    agent_utts = [u for u in ctrl.utterances if u.speaker == "agent"]
    assert all(u.status != "final" for u in agent_utts)
    assert len(llm.calls) == 1


async def test_f05_non_send_error_in_turn_does_not_poison_controller_or_next_utterance():
    mode = load_modes()["system_design"]

    class BadStreamLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs: Any) -> None:
            super().__init__(worker, **kwargs)
            self.fail_sync_once = True

        def stream(self, messages, *, max_tokens, cancel_event):
            if self.fail_sync_once:
                self.fail_sync_once = False
                raise RuntimeError("sync stream setup boom")
            return super().stream(messages, max_tokens=max_tokens, cancel_event=cancel_event)

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4 + [0.1] * 22 + [0.9] * 4 + [0.1] * 22)
        llm = BadStreamLLM(worker, responses=("Should work now.",))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("first", "second")),
            final_stt=FakeFinalSTT(worker, transcripts=("First.", "Second.")),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_protocol_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()

        for _ in range(42):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.wait_for_turn()

        assert ctrl.state == SessionState.ACTIVE_LISTENING
        assert any(e["type"] == "error" and e["recoverable"] is True for e in ctrl.events)

        for _ in range(42):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.wait_for_turn()

    agent_utts = [u for u in ctrl.utterances if u.speaker == "agent"]
    assert len(agent_utts) == 1
    assert agent_utts[0].text == "Should work now."
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_f06_protocol_literal_playback_ack_completes_turn_without_end_of_turn_flag():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    eot_frames: list[AudioFrame] = []
    eot_seen = asyncio.Event()

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            eot_frames.append(frame)
            eot_seen.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("One two.", "Three four.", "Five six."))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=10)
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_end_slack_s=10.0),
            on_audio_down=on_audio_down,
        )
        await ctrl.start()

        t1 = ctrl.start_assistant_turn("First.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)
        ctrl.submit_playback_ack(eot_frames[-1].turn_id, played_ms=40, last_chunk_idx=1)
        await asyncio.sleep(0)
        assert ctrl.state == SessionState.ACTIVE_SPEAKING
        assert not t1.done()

        ctrl.submit_playback_ack(
            eot_frames[-1].turn_id,
            played_ms=eot_frames[-1].ts_ms,
            last_chunk_idx=eot_frames[-1].seq,
        )
        await asyncio.wait_for(t1, timeout=0.5)
        assert ctrl.state == SessionState.ACTIVE_LISTENING

        eot_seen.clear()
        t2 = ctrl.start_assistant_turn("Second.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)
        ctrl.submit_playback_ack(eot_frames[-1].turn_id, played_ms=eot_frames[-1].ts_ms)
        await asyncio.wait_for(t2, timeout=0.5)
        assert ctrl.state == SessionState.ACTIVE_LISTENING

        eot_seen.clear()
        t3 = ctrl.start_assistant_turn("Third.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)
        ctrl.submit_playback_ack(
            eot_frames[-1].turn_id,
            played_ms=10,
            last_chunk_idx=eot_frames[-1].seq - 1,
        )
        await asyncio.wait_for(t3, timeout=0.5)
        assert ctrl.state == SessionState.ACTIVE_LISTENING


async def test_f07_inflight_final_stt_after_end_emits_nothing_and_starts_no_turn():
    mode = load_modes()["system_design"]
    stt_entered = asyncio.Event()
    stt_release = threading.Event()
    loop = asyncio.get_running_loop()

    class GatedFinalSTT(FakeFinalSTT):
        def _transcribe_sync(self, pcm_16k: bytes, hotwords: tuple[str, ...] = ()) -> str:
            loop.call_soon_threadsafe(stt_entered.set)
            stt_release.wait(timeout=2.0)
            return super()._transcribe_sync(pcm_16k, hotwords)

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4 + [0.1] * 22)
        final_stt = GatedFinalSTT(worker, transcripts=("Spoken before end.",))
        llm = FakeLLM(worker, responses=("Reply.",))
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=final_stt,
            llm=llm,
            tts=FakeTTS(worker),
            clock=FakeClock(),
        )
        await ctrl.start()

        async def feed_speech() -> None:
            for _ in range(42):
                await ctrl.handle_audio_up(pcm_20ms())

        feed_task = asyncio.create_task(feed_speech())
        await asyncio.wait_for(stt_entered.wait(), timeout=2.0)
        await ctrl.end()
        events_at_end = len(ctrl.events)
        stt_release.set()
        await asyncio.wait_for(feed_task, timeout=2.0)
        await ctrl.wait_for_turn()

    assert ctrl.state == SessionState.ENDED
    assert ctrl.events[events_at_end:] == []
    assert ctrl.history == []
    assert llm.ops == []


async def test_f07_inflight_final_stt_after_pause_commits_history_without_emit_or_turn():
    mode = load_modes()["system_design"]
    stt_entered = asyncio.Event()
    stt_release = threading.Event()
    loop = asyncio.get_running_loop()

    class GatedFinalSTT(FakeFinalSTT):
        def _transcribe_sync(self, pcm_16k: bytes, hotwords: tuple[str, ...] = ()) -> str:
            loop.call_soon_threadsafe(stt_entered.set)
            stt_release.wait(timeout=2.0)
            return super()._transcribe_sync(pcm_16k, hotwords)

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4 + [0.1] * 22)
        final_stt = GatedFinalSTT(worker, transcripts=("Spoken before pause.",))
        llm = FakeLLM(worker, responses=("Reply.",))
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=final_stt,
            llm=llm,
            tts=FakeTTS(worker),
            clock=FakeClock(),
        )
        await ctrl.start()

        async def feed_speech() -> None:
            for _ in range(42):
                await ctrl.handle_audio_up(pcm_20ms())

        feed_task = asyncio.create_task(feed_speech())
        await asyncio.wait_for(stt_entered.wait(), timeout=2.0)
        await ctrl.pause()
        events_at_pause = len(ctrl.events)
        stt_release.set()
        await asyncio.wait_for(feed_task, timeout=2.0)
        await ctrl.wait_for_turn()

    assert ctrl.state == SessionState.PAUSED
    assert ctrl.events[events_at_pause:] == []
    assert ctrl.history == [{"role": "user", "content": "Spoken before pause."}]
    assert llm.ops == []


async def test_f07_pause_during_barge_in_async_emit_leaves_clean_paused_state():
    mode = load_modes()["system_design"]
    speaking = asyncio.Event()
    stop_entered = asyncio.Event()
    stop_release = asyncio.Event()

    async def on_event(ev: dict[str, Any]) -> None:
        if ev["type"] == "session.state" and ev["state"] == "active_speaking":
            speaking.set()
        elif ev["type"] == "tts.stop":
            stop_entered.set()
            await stop_release.wait()

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 10)
        llm = FakeLLM(worker, responses=("One two three four five.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=10, chunk_delay_s=0.0)
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("hey", "wait")),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.02, playback_end_slack_s=5.0),
            on_event=on_event,
        )
        await ctrl.start()
        t1 = ctrl.start_assistant_turn("Explain.")
        await asyncio.wait_for(speaking.wait(), timeout=2.0)

        async def barge_audio() -> None:
            for _ in range(12):
                await ctrl.handle_audio_up(pcm_20ms())

        audio_task = asyncio.create_task(barge_audio())
        await asyncio.wait_for(stop_entered.wait(), timeout=2.0)
        pause_task = asyncio.create_task(ctrl.pause())
        await asyncio.wait_for(pause_task, timeout=1.0)
        paused_idx = next(
            i
            for i, e in enumerate(ctrl.events)
            if e.get("type") == "session.state" and e.get("state") == "paused"
        )
        stop_release.set()
        await asyncio.wait_for(asyncio.gather(audio_task, t1), timeout=2.0)

    assert ctrl.state == SessionState.PAUSED
    assert ctrl.events[paused_idx + 1 :] == []


async def test_f07_pause_during_active_speaking_emit_sends_no_audio_down_after_tts_stop():
    mode = load_modes()["system_design"]
    speaking_emit_entered = asyncio.Event()
    speaking_emit_release = asyncio.Event()
    timeline: list[str] = []

    async def on_event(ev: dict[str, Any]) -> None:
        tag = f"{ev['type']}:{ev.get('state') or ev.get('reason') or ev.get('code') or ''}"
        timeline.append(tag)
        if ev["type"] == "session.state" and ev["state"] == "active_speaking":
            speaking_emit_entered.set()
            await speaking_emit_release.wait()

    def on_audio_down(frame: AudioFrame) -> None:
        timeline.append(f"AUDIO_DOWN:turn={frame.turn_id}:seq={frame.seq}")

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Hello world.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=2)
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.02),
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        await ctrl.start()
        t1 = ctrl.start_assistant_turn("Hi.")
        await asyncio.wait_for(speaking_emit_entered.wait(), timeout=2.0)
        pause_task = asyncio.create_task(ctrl.pause())
        await asyncio.sleep(0)
        speaking_emit_release.set()
        await asyncio.wait_for(asyncio.gather(pause_task, t1), timeout=2.0)

    stop_idx = next(i for i, item in enumerate(timeline) if item.startswith("tts.stop:"))
    assert not any(item.startswith("AUDIO_DOWN:") for item in timeline[stop_idx:])


async def test_f07_resume_during_pause_ack_wait_waits_for_pause_and_keeps_post_resume_speech():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=10.0)
    speaking = asyncio.Event()
    stop_seen = asyncio.Event()
    stop_turn: list[int] = []

    def on_event(ev: dict[str, Any]) -> None:
        if ev["type"] == "session.state" and ev["state"] == "active_speaking":
            speaking.set()
        elif ev["type"] == "tts.stop":
            stop_turn.append(ev["turn_id"])
            stop_seen.set()

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 6 + [0.1] * 12)
        final_stt = FakeFinalSTT(worker, transcripts=("Post-resume speech.",))
        llm = FakeLLM(worker, responses=("Agent speaking long sentence here.", "Next."))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=10, chunk_delay_s=0.0)
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("post", "resume")),
            final_stt=final_stt,
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.5, playback_end_slack_s=5.0),
            on_event=on_event,
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        t1 = ctrl.start_assistant_turn("Start.")
        await asyncio.wait_for(speaking.wait(), timeout=2.0)

        pause_task = asyncio.create_task(ctrl.pause())
        await asyncio.wait_for(stop_seen.wait(), timeout=2.0)
        resume_task = asyncio.create_task(ctrl.resume())
        await asyncio.sleep(0)
        assert not resume_task.done()

        ctrl.submit_playback_ack(stop_turn[0], played_ms=40)
        await asyncio.wait_for(asyncio.gather(pause_task, resume_task, t1), timeout=2.0)
        assert ctrl.state == SessionState.ACTIVE_LISTENING

        for _ in range(10):
            await ctrl.handle_audio_up(pcm_20ms())
        assert len(final_stt.calls) == 0


async def test_f08_watchdog_sets_cancel_event_before_closing_async_iterators():
    mode = load_modes()["system_design"]

    class CleanupLLM(FakeLLM):
        async def stream(self, messages, *, max_tokens, cancel_event):
            try:
                async for tok in super().stream(
                    messages, max_tokens=max_tokens, cancel_event=cancel_event
                ):
                    yield tok
            finally:
                await self._worker.run(lambda: None)

    class CleanupTTS(FakeTTS):
        async def synthesize(self, text, *, cancel_event, voice=None, speed=None):
            try:
                async for chunk in super().synthesize(
                    text, cancel_event=cancel_event, voice=voice, speed=speed
                ):
                    yield chunk
            finally:
                await self._worker.run(lambda: None)

    with GpuWorker() as worker:
        llm = CleanupLLM(worker, responses=("Slow.",), first_token_delay_s=5.0)
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker),
            watchdogs=WatchdogConfig(llm_ttft_timeout_s=0.05),
        )
        await ctrl.start()
        await asyncio.wait_for(ctrl.run_assistant_turn("Hi."), timeout=0.5)
        assert ctrl.state == SessionState.ACTIVE_LISTENING
        assert any(e["type"] == "error" and e["code"] == "llm_timeout" for e in ctrl.events)

    with GpuWorker() as worker:
        llm2 = FakeLLM(worker, responses=("Hello world.",))
        tts2 = CleanupTTS(worker, chunk_ms=20, chunks_per_word=2, chunk_delay_s=5.0)
        ctrl2 = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm2,
            tts=tts2,
            watchdogs=WatchdogConfig(tts_chunk_timeout_s=0.05),
        )
        await ctrl2.start()
        await asyncio.wait_for(ctrl2.run_assistant_turn("Hi."), timeout=0.5)
        assert ctrl2.state == SessionState.ACTIVE_LISTENING
        assert any(e["type"] == "error" and e["code"] == "tts_timeout" for e in ctrl2.events)


async def test_f09_cancel_during_thinking_records_no_empty_agent_utterance():
    mode = load_modes()["system_design"]
    stream_entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    class ObservingThinkingLLM(FakeLLM):
        def _next_tokens_sync(self, messages: list[dict[str, str]]) -> list[str]:
            loop.call_soon_threadsafe(stream_entered.set)
            return super()._next_tokens_sync(messages)

    with GpuWorker() as worker:
        llm = ObservingThinkingLLM(worker, responses=("Never spoken.",), first_token_delay_s=2.0)
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker),
            clock=FakeClock(),
        )
        await ctrl.start()
        t = ctrl.start_assistant_turn("Question.")
        await asyncio.wait_for(stream_entered.wait(), timeout=2.0)
        await ctrl.trigger_barge_in()
        await asyncio.wait_for(t, timeout=2.0)

    agent_utts = [u for u in ctrl.utterances if u.speaker == "agent"]
    assert agent_utts == []
    assert not any(e["type"] == "transcript.final" and e["speaker"] == "agent" for e in ctrl.events)
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_f09_cancel_after_eot_ack_keeps_final_and_does_not_repeat_wrap_up_or_time_up():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    timekeeper = Timekeeper(wrap_up_at_s=3300, target_s=3600, clock=clock)
    prefill_entered = asyncio.Event()
    prefill_release = threading.Event()
    loop = asyncio.get_running_loop()

    class SlowPostPrefillLLM(FakeLLM):
        def _prefill_sync(self, text: str, cancel_event: asyncio.Event | None) -> None:
            if not text.startswith("system: "):
                loop.call_soon_threadsafe(prefill_entered.set)
                prefill_release.wait(timeout=2.0)
            super()._prefill_sync(text, cancel_event)

    def on_eot_ack(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            ctrl_ref[0].submit_playback_ack(
                frame.turn_id,
                played_ms=frame.ts_ms,
                last_chunk_idx=frame.seq,
                end_of_turn=True,
            )

    with GpuWorker() as worker:
        llm = SlowPostPrefillLLM(worker, responses=("Full answer.", "Next answer."))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=2)
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            timekeeper=timekeeper,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.05),
            on_audio_down=on_eot_ack,
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        clock.advance(3600)
        t1 = ctrl.start_assistant_turn("Final thoughts.")
        await asyncio.wait_for(prefill_entered.wait(), timeout=2.0)
        barge_task = asyncio.create_task(ctrl.trigger_barge_in())
        await asyncio.sleep(0)
        prefill_release.set()
        await asyncio.wait_for(asyncio.gather(barge_task, t1), timeout=2.0)

        agent_utts = [u for u in ctrl.utterances if u.speaker == "agent"]
        assert len(agent_utts) == 1
        assert agent_utts[0].status == "final"
        assert [e for e in ctrl.events if e["type"] == "tts.stop"] == []

        await ctrl.run_assistant_turn("One more thing.")

    closing_count = sum(1 for c in tts.calls if c == TIME_UP_CLOSING_LINE)
    wrap_up_calls = [i for i, c in enumerate(llm.calls) if WRAP_UP_INSTRUCTION in c[-1]["content"]]
    assert closing_count == 1
    assert wrap_up_calls == [0]


async def test_f09_cancel_during_failed_restore_emits_kv_restore_failed_once():
    mode = load_modes()["system_design"]
    restore_entered = asyncio.Event()
    restore_release = threading.Event()
    loop = asyncio.get_running_loop()

    class SlowFailRestoreLLM(FakeLLM):
        def _restore_sync(self, checkpoint: Any) -> None:
            loop.call_soon_threadsafe(restore_entered.set)
            restore_release.wait(timeout=2.0)
            raise RuntimeError("restore always fails")

    with GpuWorker() as worker:
        llm = SlowFailRestoreLLM(worker, responses=("Answer.",))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=2),
            clock=FakeClock(),
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.05),
            on_audio_down=make_protocol_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        t = ctrl.start_assistant_turn("Ask.")
        await asyncio.wait_for(restore_entered.wait(), timeout=2.0)
        barge = asyncio.create_task(ctrl.trigger_barge_in())
        await asyncio.sleep(0)
        restore_release.set()
        await asyncio.wait_for(asyncio.gather(barge, t), timeout=2.0)

    kv_errs = [e for e in ctrl.events if e.get("code") == "kv_restore_failed"]
    agent_utts = [u for u in ctrl.utterances if u.speaker == "agent"]
    assert len(kv_errs) == 1
    assert agent_utts[0].status == "final"


async def test_f10_end_cancels_pending_kv_task_and_leaves_no_background_work():
    mode = load_modes()["system_design"]
    release = threading.Event()
    started = asyncio.Event()
    loop = asyncio.get_running_loop()

    class BlockingLLM(FakeLLM):
        def _emit_token_sync(self, token, delay_s, cancel_event):
            loop.call_soon_threadsafe(started.set)
            release.wait(timeout=2.0)
            return token

    worker = GpuWorker()
    try:
        llm = BlockingLLM(worker, responses=("Stall.",))
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker),
            watchdogs=WatchdogConfig(llm_ttft_timeout_s=0.05),
        )
        await ctrl.start()
        await ctrl.run_assistant_turn("Stall me.")
        await asyncio.wait_for(ctrl.end(), timeout=0.5)
        events_at_end = len(ctrl.events)
        assert not ctrl._kv.has_pending
        if hasattr(ctrl, "has_pending_tasks"):
            assert not ctrl.has_pending_tasks
    finally:
        release.set()
        worker.close()
    await asyncio.sleep(0)
    assert ctrl.events[events_at_end:] == []


async def test_f10_cancel_queued_turn_before_start_does_not_block_pause_on_prefill():
    mode = load_modes()["system_design"]
    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Turn 1.", "Turn 2."), prefill_delay_s=0.0)
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=1)
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            on_audio_down=make_protocol_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        await ctrl.run_assistant_turn("First")
        llm.prefill_delay_s = 2.0
        t2 = ctrl.start_assistant_turn("Second")
        t0 = time.monotonic()
        await asyncio.wait_for(ctrl.pause(), timeout=0.5)
        elapsed = time.monotonic() - t0
        await asyncio.wait_for(t2, timeout=0.5)

    assert elapsed < 0.4
    assert ctrl.state == SessionState.PAUSED


async def test_f11_flush_resets_streaming_stt_when_finalize_raises():
    mode = load_modes()["system_design"]
    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 6)
        stt = FakeStreamingSTT(worker, words=("stale1", "stale2", "fresh"))
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=stt,
            final_stt=FakeFinalSTT(worker),
            llm=FakeLLM(worker),
            tts=FakeTTS(worker),
            clock=FakeClock(),
        )
        await ctrl.start()
        for _ in range(10):
            await ctrl.handle_audio_up(pcm_20ms())
        stt.fail_with = RuntimeError("finalize crash")
        await ctrl.pause()
        stt.fail_with = None
        assert (await stt.finalize()).text == ""


async def test_f11_handle_audio_up_recovers_from_stt_feed_finalize_and_transcribe_errors():
    mode = load_modes()["system_design"]
    with GpuWorker() as worker:
        vad = FakeVAD(
            [0.9] * 4 + [0.9] * 4 + [0.1] * 22 + [0.9] * 4 + [0.1] * 22 + [0.9] * 4 + [0.1] * 22
        )
        stt = FakeStreamingSTT(worker, words=("w1", "w2", "w3", "w4"))
        final_stt = FakeFinalSTT(worker, transcripts=("Recovered speech.",))
        llm = FakeLLM(worker, responses=("Got it.",))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=stt,
            final_stt=final_stt,
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_protocol_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()

        stt.fail_with = RuntimeError("feed boom")
        for _ in range(7):
            await ctrl.handle_audio_up(pcm_20ms())
        stt.fail_with = None
        assert (await stt.finalize()).text == ""

        orig_finalize = stt._finalize_sync

        def fail_finalize_once():
            stt._finalize_sync = orig_finalize  # type: ignore[method-assign]
            raise RuntimeError("finalize boom")

        stt._finalize_sync = fail_finalize_once  # type: ignore[method-assign]
        for _ in range(42):
            await ctrl.handle_audio_up(pcm_20ms())
        assert (await stt.finalize()).text == ""

        final_stt.fail_with = RuntimeError("transcribe boom")
        for _ in range(42):
            await ctrl.handle_audio_up(pcm_20ms())
        final_stt.fail_with = None

        for _ in range(42):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.wait_for_turn()

    errors = [e for e in ctrl.events if e["type"] == "error"]
    assert len(errors) >= 3
    assert all(e["recoverable"] is True for e in errors)
    assert any(u.speaker == "user" and u.text == "Recovered speech." for u in ctrl.utterances)
    assert any(u.speaker == "agent" and u.text == "Got it." for u in ctrl.utterances)


async def test_f12_non_1ms_aligned_tts_chunks_accumulate_bytes_without_ms_drift():
    mode = load_modes()["system_design"]
    clock = FakeClock()

    class OddChunkTTS(FakeTTS):
        def _chunk_bytes(self) -> int:
            return 512

    eot_frames: list[AudioFrame] = []
    eot_seen = asyncio.Event()

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            eot_frames.append(frame)
            eot_seen.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("one two three four five six seven eight nine ten",))
        tts = OddChunkTTS(worker, chunks_per_word=10)
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_audio_down=on_audio_down,
        )
        await ctrl.start()
        t = ctrl.start_assistant_turn("Count.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)
        ctrl.submit_playback_ack(
            eot_frames[0].turn_id,
            played_ms=5000,
            last_chunk_idx=eot_frames[0].seq,
            end_of_turn=True,
        )
        await asyncio.wait_for(t, timeout=2.0)

    total_bytes = sum(len(f.pcm) for f in ctrl.audio_down)
    expected_ms = (total_bytes * 1000) // (24000 * 2)
    assert expected_ms == 1066
    assert eot_frames[0].ts_ms == expected_ms
    agent_utts = [u for u in ctrl.utterances if u.speaker == "agent"]
    assert agent_utts[0].played_ms == expected_ms


async def test_f13_buffered_onset_windows_fed_sequentially_with_per_window_session_ms():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=1.0)
    seen_ms: list[int] = []
    in_flight = 0
    max_in_flight = 0

    class ObservingStreamingSTT(FakeStreamingSTT):
        async def feed(self, pcm_16k: bytes, session_ms: int):
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            seen_ms.append(session_ms)
            try:
                await asyncio.sleep(0)
                return await super().feed(pcm_16k, session_ms)
            finally:
                in_flight -= 1

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4)
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=ObservingStreamingSTT(worker, words=("a", "b", "c", "d")),
            final_stt=FakeFinalSTT(worker),
            llm=FakeLLM(worker),
            tts=FakeTTS(worker),
            clock=clock,
        )
        await ctrl.start()
        for _ in range(7):
            clock.advance(0.02)
            await ctrl.handle_audio_up(pcm_20ms())

    assert len(seen_ms) == 4
    assert max_in_flight == 1
    assert seen_ms == sorted(seen_ms)
    assert len(set(seen_ms)) == 4

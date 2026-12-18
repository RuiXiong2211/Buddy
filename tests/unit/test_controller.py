import asyncio
import logging
import threading
import time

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
from voice_agent.protocol.codec import FLAG_END_OF_TURN, AudioFrame
from voice_agent.session.controller import (
    TIME_UP_CLOSING_LINE,
    WRAP_UP_INSTRUCTION,
    SynthesizedClause,
    TurnController,
    WatchdogConfig,
    render_history,
    truncate_to_played_ms,
)
from voice_agent.session.echo_guard import EchoGuard
from voice_agent.session.state import InvalidTransitionError, SessionState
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


def make_auto_ack(controller_ref: list[TurnController]):
    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            controller_ref[0].submit_playback_ack(
                frame.turn_id,
                played_ms=frame.ts_ms,
                last_chunk_idx=frame.seq,
            )

    return on_audio_down


def test_truncate_to_played_ms_aligns_to_clauses_and_proportional_words():
    clauses = [
        SynthesizedClause(text="First clause here.", start_ms=0, end_ms=300),
        SynthesizedClause(text="one two three four", start_ms=300, end_ms=700),
    ]
    assert truncate_to_played_ms(clauses, 0) == ""
    assert truncate_to_played_ms(clauses, 300) == "First clause here."
    assert truncate_to_played_ms(clauses, 500) == "First clause here. one two"
    assert truncate_to_played_ms(clauses, 900) == "First clause here. one two three four"


async def test_full_voice_turn_normalizes_fillers_and_runs_checkpoint_restore_prefill():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4 + [0.1] * 24)
        streaming_stt = FakeStreamingSTT(worker, words=("we", "use", "ah", "kafka"))
        final_stt = FakeFinalSTT(worker, transcripts=("We use ah Kafka.",))
        llm = FakeLLM(worker, responses=("Good choice. How do you partition?",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=2)
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=streaming_stt,
            final_stt=final_stt,
            llm=llm,
            tts=tts,
            clock=clock,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()
        for _ in range(46):
            await controller.handle_audio_up(pcm_20ms())
        await controller.wait_for_turn()

    assert controller.state == SessionState.ACTIVE_LISTENING
    assert len(controller.received_user_pcm) == 46
    assert final_stt.calls[0][1] == mode.hotwords
    assert controller.utterances[0].speaker == "user"
    assert controller.utterances[0].text == "We use uh Kafka."
    assert controller.utterances[1].speaker == "agent"
    assert controller.utterances[1].status == "final"
    assert controller.utterances[1].text == "Good choice. How do you partition?"
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_barge_in_with_playback_ack_truncates_and_reprefills_heard_prefix():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=("First clause done. one two three four",),
            token_delay_s=0.002,
        )
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=5, chunk_delay_s=0.005)

        enough_audio = asyncio.Event()
        controller_ref: list[TurnController] = []

        def on_event(event: dict) -> None:
            if event["type"] == "tts.stop":
                controller_ref[0].submit_playback_ack(event["turn_id"], played_ms=300)

        def on_audio_down(frame: AudioFrame) -> None:
            if frame.seq >= 18:
                enough_audio.set()

        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        controller_ref.append(controller)
        await controller.start()

        turn_task = controller.start_assistant_turn("Let us design a queue.")
        await asyncio.wait_for(enough_audio.wait(), timeout=2.0)
        await controller.trigger_barge_in()
        await turn_task

    assert controller.state == SessionState.ACTIVE_LISTENING
    stops = [e for e in controller.events if e["type"] == "tts.stop"]
    assert len(stops) == 1 and stops[0]["reason"] == "barge_in"
    agent_utts = [u for u in controller.utterances if u.speaker == "agent"]
    assert len(agent_utts) == 1
    assert agent_utts[0].status == "interrupted"
    assert agent_utts[0].played_ms == 300
    assert agent_utts[0].text == "First clause done."
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)
    assert controller.history[-1] == {"role": "assistant", "content": "First clause done."}


async def test_barge_in_playback_ack_timeout_falls_back_to_server_elapsed_ms():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=10.0)
    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("First clause done. Second clause here.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=5, chunk_delay_s=0.005)
        enough_audio = asyncio.Event()

        def on_audio_down(frame: AudioFrame) -> None:
            if frame.seq >= 18:
                enough_audio.set()

        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.05),
            on_audio_down=on_audio_down,
        )
        await controller.start()

        turn_task = controller.start_assistant_turn("Explain sharding.")
        await asyncio.wait_for(enough_audio.wait(), timeout=2.0)
        clock.advance(0.3)
        await controller.trigger_barge_in()
        await turn_task

    agent_utt = [u for u in controller.utterances if u.speaker == "agent"][0]
    assert agent_utt.status == "interrupted"
    assert agent_utt.played_ms == 300
    assert agent_utt.text == "First clause done."


async def test_echo_guard_requires_200ms_to_barge_in_and_never_drops_user_pcm():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    with GpuWorker() as worker:
        vad = FakeVAD([0.8] * 10)
        llm = FakeLLM(worker, responses=("First clause done. Second clause continues.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=10, chunk_delay_s=0.0)
        enough_audio = asyncio.Event()

        def on_audio_down(frame: AudioFrame) -> None:
            if frame.seq >= 5:
                enough_audio.set()

        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            echo_guard=EchoGuard(speaking_ms=200, idle_ms=100, headphones=False),
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.02),
            on_audio_down=on_audio_down,
        )
        await controller.start()
        turn_task = controller.start_assistant_turn("Start.")
        await asyncio.wait_for(enough_audio.wait(), timeout=2.0)
        clock.advance(0.1)

        for _ in range(11):
            await controller.handle_audio_up(pcm_20ms())
        assert controller.state == SessionState.ACTIVE_SPEAKING

        await controller.handle_audio_up(pcm_20ms())
        await turn_task

    assert controller.state == SessionState.ACTIVE_LISTENING
    assert len(controller.received_user_pcm) == 12
    stops = [e for e in controller.events if e["type"] == "tts.stop"]
    assert len(stops) == 1
    assert stops[0]["reason"] == "barge_in"
    agent_utts = [u for u in controller.utterances if u.speaker == "agent"]
    assert len(agent_utts) == 1
    assert agent_utts[0].status == "interrupted"


async def test_ten_second_llm_stall_recovers_to_active_listening_via_watchdog():
    mode = load_modes()["system_design"]
    clock_cond = threading.Condition()
    injected_now = [0.0]

    def blocking_sleep(seconds: float) -> None:
        target = injected_now[0] + seconds
        with clock_cond:
            while injected_now[0] < target:
                clock_cond.wait(timeout=0.05)

    def advance_injected(seconds: float) -> None:
        with clock_cond:
            injected_now[0] += seconds
            clock_cond.notify_all()

    class NonCancellableLLM(FakeLLM):
        def _emit_token_sync(self, token, delay_s, cancel_event):
            self.kv_state.append(token)
            blocking_sleep(10.0)
            return token

    with GpuWorker() as worker:
        llm = NonCancellableLLM(worker, responses=("Never arrives.",))
        tts = FakeTTS(worker)
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            watchdogs=WatchdogConfig(llm_ttft_timeout_s=0.05),
        )
        await controller.start()
        try:
            await asyncio.wait_for(controller.run_assistant_turn("Hello?"), timeout=2.0)
            assert controller.state == SessionState.ACTIVE_LISTENING
            errors = [e for e in controller.events if e["type"] == "error"]
            assert len(errors) == 1
            assert errors[0]["code"] == "llm_timeout"
            assert errors[0]["recoverable"] is True
            event_types = [e["type"] for e in controller.events]
            stop_idx = event_types.index("tts.stop")
            err_idx = event_types.index("error")
            listening_indices = [
                i
                for i, e in enumerate(controller.events)
                if e["type"] == "session.state" and e["state"] == "active_listening"
            ]
            assert stop_idx < listening_indices[-1]
            assert err_idx < listening_indices[-1]
            assert "".join(llm.kv_state) != render_history(mode.system_prompt, controller.history)
        finally:
            advance_injected(10.0)
        await asyncio.wait_for(controller.wait_for_background(), timeout=2.0)

    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_wrap_up_instruction_applies_to_next_turn_only_not_system_prefix():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    timekeeper = Timekeeper(wrap_up_at_s=3300, target_s=3600, clock=clock)
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=(
                "Turn one reply.",
                "Please summarize your design and biggest risk.",
                "Great summary.",
            ),
        )
        tts = FakeTTS(worker)
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            timekeeper=timekeeper,
            clock=clock,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()

        await controller.run_assistant_turn("Turn one.")
        clock.advance(3300)
        await controller.run_assistant_turn("Turn two.")
        clock.advance(60)
        await controller.run_assistant_turn("Turn three.")

    for call in llm.calls:
        assert call[0] == {"role": "system", "content": mode.system_prompt}
        assert WRAP_UP_INSTRUCTION not in call[0]["content"]

    assert WRAP_UP_INSTRUCTION not in llm.calls[0][-1]["content"]
    assert WRAP_UP_INSTRUCTION in llm.calls[1][-1]["content"]
    assert WRAP_UP_INSTRUCTION not in llm.calls[2][-1]["content"]
    assert all(WRAP_UP_INSTRUCTION not in msg["content"] for msg in controller.history)

    timer_signals = [e["signal"] for e in controller.events if e["type"] == "timer.signal"]
    assert timer_signals == ["wrap_up"]


async def test_time_up_speaks_closing_line_and_does_not_end_session():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    timekeeper = Timekeeper(wrap_up_at_s=3300, target_s=3600, clock=clock)
    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Final point noted.",))
        tts = FakeTTS(worker)
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            timekeeper=timekeeper,
            clock=clock,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()
        clock.advance(3600)
        await controller.run_assistant_turn("Here is my closing summary.")

    assert controller.state == SessionState.ACTIVE_LISTENING
    assert TIME_UP_CLOSING_LINE in tts.calls
    signals = [e["signal"] for e in controller.events if e["type"] == "timer.signal"]
    assert signals == ["wrap_up", "time_up"]


async def test_pause_and_disconnect_freeze_clock_and_transition_cleanly():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    with GpuWorker() as worker:
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=FakeLLM(worker),
            tts=FakeTTS(worker),
            clock=clock,
        )
        await controller.start()
        clock.advance(10)
        await controller.pause()
        assert controller.state == SessionState.PAUSED
        clock.advance(100)
        assert controller.timekeeper.elapsed_ms == 10_000

        await controller.resume()
        assert controller.state == SessionState.ACTIVE_LISTENING
        clock.advance(5)
        await controller.disconnect()
        assert controller.state == SessionState.DISCONNECTED_GRACE
        clock.advance(50)
        assert controller.timekeeper.elapsed_ms == 15_000

        await controller.reconnect()
        assert controller.state == SessionState.ACTIVE_LISTENING
        await controller.disconnect()
        await controller.grace_expired()
        assert controller.state == SessionState.PAUSED
        await controller.end()
        assert controller.state == SessionState.ENDED


async def test_active_speaking_lasts_until_realtime_playback_ends_and_barge_in_truncates():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=100.0)
    with GpuWorker() as worker:
        ten_words = "one two three four five six seven eight nine ten"
        vad = FakeVAD([0.9] * 20)
        llm = FakeLLM(worker, responses=(ten_words, "Short answer."))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=50, chunk_delay_s=0.0)

        class FakeRealtimeClient:
            def __init__(self, ctrl: TurnController) -> None:
                self.ctrl = ctrl
                self.started_at: float | None = None
                self.total_ms = 0
                self.last_chunk_idx = -1
                self.active_turn_id: int | None = None
                self.synth_done = asyncio.Event()

            def on_audio_down(self, frame: AudioFrame) -> None:
                if frame.end_of_turn:
                    self.synth_done.set()
                    return
                if self.active_turn_id != frame.turn_id:
                    self.active_turn_id = frame.turn_id
                    self.started_at = clock()
                    self.total_ms = 0
                self.total_ms += (len(frame.pcm) * 1000) // (24000 * 2)
                self.last_chunk_idx = frame.seq

            def played_ms(self) -> int:
                if self.started_at is None:
                    return 0
                elapsed = int(round((clock() - self.started_at) * 1000))
                return max(0, min(elapsed, self.total_ms))

            def on_event(self, event: dict) -> None:
                if event["type"] == "tts.stop":
                    self.ctrl.submit_playback_ack(
                        event["turn_id"],
                        played_ms=self.played_ms(),
                        last_chunk_idx=self.last_chunk_idx,
                    )

            def finish_playback(self) -> None:
                assert self.active_turn_id is not None
                remaining_s = max(0.0, (self.total_ms - self.played_ms()) / 1000.0)
                clock.advance(remaining_s)
                self.ctrl.submit_playback_ack(
                    self.active_turn_id,
                    played_ms=self.total_ms,
                    last_chunk_idx=self.last_chunk_idx,
                )

        client_ref: list[FakeRealtimeClient] = []
        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_event=lambda e: client_ref[0].on_event(e),
            on_audio_down=lambda f: client_ref[0].on_audio_down(f),
        )
        client = FakeRealtimeClient(controller)
        client_ref.append(client)
        await controller.start()

        turn_task = controller.start_assistant_turn("Explain sharding.")
        await asyncio.wait_for(client.synth_done.wait(), timeout=2.0)

        assert client.total_ms == 10_000
        assert controller.state == SessionState.ACTIVE_SPEAKING
        clock.advance(3.0)

        for _ in range(7):
            await controller.handle_audio_up(pcm_20ms())
        assert controller.state == SessionState.ACTIVE_SPEAKING

        for _ in range(5):
            await controller.handle_audio_up(pcm_20ms())
        await asyncio.wait_for(turn_task, timeout=2.0)

        assert controller.state == SessionState.ACTIVE_LISTENING
        stops = [e for e in controller.events if e["type"] == "tts.stop"]
        assert len(stops) == 1 and stops[0]["reason"] == "barge_in"
        agent_utts = [u for u in controller.utterances if u.speaker == "agent"]
        assert len(agent_utts) == 1
        assert agent_utts[0].status == "interrupted"
        assert agent_utts[0].played_ms == 3000
        assert agent_utts[0].text == "one two three"

        client.synth_done.clear()
        turn2 = controller.start_assistant_turn("Give a short answer.")
        await asyncio.wait_for(client.synth_done.wait(), timeout=2.0)
        assert controller.state == SessionState.ACTIVE_SPEAKING
        client.finish_playback()
        await asyncio.wait_for(turn2, timeout=2.0)
        assert controller.state == SessionState.ACTIVE_LISTENING
        assert controller.utterances[-1].status == "final"
        assert controller.utterances[-1].text == "Short answer."


async def test_llm_and_tts_exceptions_recover_to_active_listening_and_allow_next_turn():
    mode = load_modes()["system_design"]
    clock = FakeClock()

    class FailOnSecondChunkTTS(FakeTTS):
        fail_with: Exception | None

        def __init__(self, worker: GpuWorker) -> None:
            super().__init__(worker, chunk_ms=20, chunks_per_word=2)
            self._emitted = 0
            self.fail_on_second = False

        def _synth_chunk_sync(self, cancel_event: asyncio.Event) -> bytes | None:
            self._emitted += 1
            if self.fail_on_second and self._emitted == 2:
                self.fail_with = RuntimeError("tts boom mid speaking")
            return super()._synth_chunk_sync(cancel_event)

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4 + [0.1] * 24)
        llm = FakeLLM(
            worker,
            responses=("Recovered after failures.",),
            fail_with=RuntimeError("llm boom"),
        )
        tts = FailOnSecondChunkTTS(worker)
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("hello", "again")),
            final_stt=FakeFinalSTT(worker, transcripts=("Hello again.",)),
            llm=llm,
            tts=tts,
            clock=clock,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()

        await controller.run_assistant_turn("First try.")
        assert controller.state == SessionState.ACTIVE_LISTENING
        errors = [e for e in controller.events if e["type"] == "error"]
        assert len(errors) == 1
        assert errors[0]["recoverable"] is True

        llm.fail_with = None
        tts.fail_on_second = True
        await controller.run_assistant_turn("Second try.")
        assert controller.state == SessionState.ACTIVE_LISTENING
        errors = [e for e in controller.events if e["type"] == "error"]
        assert len(errors) == 2
        assert errors[1]["recoverable"] is True

        tts.fail_on_second = False
        tts.fail_with = None
        for _ in range(46):
            await controller.handle_audio_up(pcm_20ms())
        await controller.wait_for_turn()

    assert controller.state == SessionState.ACTIVE_LISTENING
    agent_utts = [u for u in controller.utterances if u.speaker == "agent"]
    assert len(agent_utts) == 1
    assert agent_utts[0].status == "final"
    assert agent_utts[0].text == "Recovered after failures."


async def test_truncation_of_clause_cut_off_mid_synthesis_bounds_heard_words():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    with GpuWorker() as worker:
        ten_words = "one two three four five six seven eight nine ten"
        llm = FakeLLM(worker, responses=(ten_words,))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=5, chunk_delay_s=0.005)
        five_chunks = asyncio.Event()
        controller_ref: list[TurnController] = []

        def on_audio_down(frame: AudioFrame) -> None:
            if frame.seq == 4:
                five_chunks.set()

        def on_event(event: dict) -> None:
            if event["type"] == "tts.stop":
                controller_ref[0].submit_playback_ack(event["turn_id"], played_ms=80)

        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        controller_ref.append(controller)
        await controller.start()

        turn_task = controller.start_assistant_turn("Count.")
        await asyncio.wait_for(five_chunks.wait(), timeout=2.0)
        await controller.trigger_barge_in()
        await asyncio.wait_for(turn_task, timeout=2.0)

    agent_utt = [u for u in controller.utterances if u.speaker == "agent"][0]
    assert agent_utt.status == "interrupted"
    assert agent_utt.played_ms == 80
    assert len(agent_utt.text.split()) <= 1


async def test_barge_in_during_restore_prefill_after_eot_ack_preserves_final_turn():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    with GpuWorker() as worker:
        prefill_entered = asyncio.Event()
        prefill_release = threading.Event()
        loop = asyncio.get_running_loop()

        class SlowPrefillLLM(FakeLLM):
            def _prefill_sync(self, text, cancel_event):
                if not text.startswith("system: "):
                    loop.call_soon_threadsafe(prefill_entered.set)
                    prefill_release.wait(timeout=2.0)
                return super()._prefill_sync(text, cancel_event)

        llm = SlowPrefillLLM(worker, responses=("One two three four.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=5, chunk_delay_s=0.0)
        controller_ref: list[TurnController] = []

        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()

        turn_task = controller.start_assistant_turn("Say four words.")
        await asyncio.wait_for(prefill_entered.wait(), timeout=2.0)
        barge_task = asyncio.create_task(controller.trigger_barge_in())
        await asyncio.sleep(0)
        prefill_release.set()
        await asyncio.wait_for(asyncio.gather(barge_task, turn_task), timeout=2.0)
        await controller.ensure_kv_synced()

    agent_utts = [u for u in controller.utterances if u.speaker == "agent"]
    assert len(agent_utts) == 1
    assert agent_utts[0].status == "final"
    assert agent_utts[0].played_ms == 400
    assert [e for e in controller.events if e["type"] == "tts.stop"] == []
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_kv_equals_canonical_system_plus_history_after_normal_interrupted_and_failed_turns():
    mode = load_modes()["system_design"]
    clock = FakeClock()

    class FailStreamToggleLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs) -> None:
            super().__init__(worker, **kwargs)
            self.fail_stream_with: Exception | None = None

        def _emit_token_sync(self, token, delay_s, cancel_event):
            if self.fail_stream_with is not None:
                raise self.fail_stream_with
            return super()._emit_token_sync(token, delay_s, cancel_event)

    with GpuWorker() as worker:
        llm = FailStreamToggleLLM(
            worker,
            responses=(
                "Normal reply.",
                "First clause done. Second clause skipped.",
                "Should fail.",
            ),
            token_delay_s=0.002,
        )
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=5, chunk_delay_s=0.002)
        controller_ref: list[TurnController] = []
        chunk_18 = asyncio.Event()
        auto_ack = [True]

        def on_audio_down(frame: AudioFrame) -> None:
            if frame.end_of_turn and auto_ack[0]:
                controller_ref[0].submit_playback_ack(
                    frame.turn_id,
                    played_ms=frame.ts_ms,
                    last_chunk_idx=frame.seq,
                )
                return
            if frame.seq >= 18:
                chunk_18.set()

        def on_event(event: dict) -> None:
            if event["type"] == "tts.stop":
                controller_ref[0].submit_playback_ack(event["turn_id"], played_ms=300)

        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        controller_ref.append(controller)
        await controller.start()

        await controller.run_assistant_turn("User one.")
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)

        auto_ack[0] = False
        chunk_18.clear()
        t2 = controller.start_assistant_turn("User two.")
        await asyncio.wait_for(chunk_18.wait(), timeout=2.0)
        await controller.trigger_barge_in()
        await asyncio.wait_for(t2, timeout=2.0)
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)
        assert "First clause done." in "".join(llm.kv_state)
        assert "Second clause skipped." not in "".join(llm.kv_state)

        llm.fail_stream_with = RuntimeError("fail turn three")
        await controller.run_assistant_turn("User three.")
        assert {"role": "user", "content": "User three."} in controller.history
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_fallback_played_ms_measured_at_tts_stop_not_after_ack_wait():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=10.0)
    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("First clause done. Second clause here.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=5, chunk_delay_s=0.005)
        enough_audio = asyncio.Event()

        def on_audio_down(frame: AudioFrame) -> None:
            if frame.seq >= 18:
                enough_audio.set()

        loop = asyncio.get_running_loop()

        def on_event(event: dict) -> None:
            if event["type"] == "tts.stop":
                loop.call_later(0.01, clock.advance, 0.3)

        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.05),
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        await controller.start()

        turn_task = controller.start_assistant_turn("Explain sharding.")
        await asyncio.wait_for(enough_audio.wait(), timeout=2.0)
        clock.advance(0.3)
        await controller.trigger_barge_in()
        await asyncio.wait_for(turn_task, timeout=2.0)

    agent_utt = [u for u in controller.utterances if u.speaker == "agent"][0]
    assert agent_utt.status == "interrupted"
    assert agent_utt.played_ms == 300


async def test_wrap_up_stays_pending_after_cancelled_and_failed_turns():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    timekeeper = Timekeeper(wrap_up_at_s=3300, target_s=3600, clock=clock)

    class FailStreamToggleLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs) -> None:
            super().__init__(worker, **kwargs)
            self.fail_stream_with: Exception | None = None

        def _emit_token_sync(self, token, delay_s, cancel_event):
            if self.fail_stream_with is not None:
                raise self.fail_stream_with
            return super()._emit_token_sync(token, delay_s, cancel_event)

    with GpuWorker() as worker:
        llm = FailStreamToggleLLM(
            worker,
            responses=(
                "Interrupted reply. More words here.",
                "Failed reply.",
                "Actual wrap up reply.",
                "Post wrap up reply.",
            ),
            token_delay_s=0.005,
        )
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=5, chunk_delay_s=0.005)
        speaking = asyncio.Event()
        controller_ref: list[TurnController] = []
        auto_ack = [False]

        def on_event(event: dict) -> None:
            if event["type"] == "session.state" and event["state"] == "active_speaking":
                speaking.set()
            elif event["type"] == "tts.stop":
                controller_ref[0].submit_playback_ack(event["turn_id"], played_ms=40)

        def on_audio_down(frame: AudioFrame) -> None:
            if frame.end_of_turn and auto_ack[0]:
                controller_ref[0].submit_playback_ack(
                    frame.turn_id,
                    played_ms=frame.ts_ms,
                    last_chunk_idx=frame.seq,
                )

        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            timekeeper=timekeeper,
            clock=clock,
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        controller_ref.append(controller)
        await controller.start()

        clock.advance(3300)
        t1 = controller.start_assistant_turn("Turn interrupted.")
        await asyncio.wait_for(speaking.wait(), timeout=2.0)
        await controller.trigger_barge_in()
        await asyncio.wait_for(t1, timeout=2.0)
        assert WRAP_UP_INSTRUCTION in llm.calls[0][-1]["content"]

        llm.fail_stream_with = RuntimeError("transient error")
        await controller.run_assistant_turn("Turn failed.")
        assert WRAP_UP_INSTRUCTION in llm.calls[1][-1]["content"]

        llm.fail_stream_with = None
        auto_ack[0] = True
        await controller.run_assistant_turn("Turn succeeds.")
        assert WRAP_UP_INSTRUCTION in llm.calls[2][-1]["content"]

        await controller.run_assistant_turn("Turn after wrap up.")
        assert WRAP_UP_INSTRUCTION not in llm.calls[3][-1]["content"]


async def test_duplicate_pause_raises_without_side_effects():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("First clause done. Second clause here.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=10, chunk_delay_s=0.01)
        speaking = asyncio.Event()

        def on_event(event: dict) -> None:
            if event["type"] == "session.state" and event["state"] == "active_speaking":
                speaking.set()

        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.05),
            on_event=on_event,
        )
        await controller.start()
        turn_task = controller.start_assistant_turn("Talk.")
        await asyncio.wait_for(speaking.wait(), timeout=2.0)

        results = await asyncio.gather(
            controller.pause(),
            controller.pause(),
            return_exceptions=True,
        )
        await asyncio.wait_for(turn_task, timeout=2.0)
        assert results[0] is None
        assert isinstance(results[1], InvalidTransitionError)
        stops = [e for e in controller.events if e["type"] == "tts.stop"]
        assert len(stops) == 1

        events_before = list(controller.events)
        with pytest.raises(InvalidTransitionError):
            await controller.pause()
        assert controller.state == SessionState.PAUSED
        assert controller.events == events_before


async def test_barge_in_buffered_pcm_reaches_stt_before_reprefill():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    with GpuWorker() as worker:
        order: list[str] = []
        vad = FakeVAD([0.9] * 20)
        stt = FakeStreamingSTT(worker, words=("wait", "stop", "please"))
        llm = FakeLLM(
            worker,
            responses=("First clause done. Second clause continues.",),
            prefill_delay_s=0.05,
        )
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=10, chunk_delay_s=0.01)
        speaking = asyncio.Event()
        controller_ref: list[TurnController] = []

        orig_feed = stt._feed_sync
        orig_prefill = llm._prefill_sync

        def tracked_feed(pcm: bytes, session_ms: int):
            order.append("stt")
            return orig_feed(pcm, session_ms)

        def tracked_prefill(text: str, cancel_event: asyncio.Event | None):
            if not text.startswith("system: "):
                order.append("prefill")
            return orig_prefill(text, cancel_event)

        stt._feed_sync = tracked_feed  # type: ignore[method-assign]
        llm._prefill_sync = tracked_prefill  # type: ignore[method-assign]

        def on_event(event: dict) -> None:
            if event["type"] == "session.state" and event["state"] == "active_speaking":
                speaking.set()
            elif event["type"] == "tts.stop":
                controller_ref[0].submit_playback_ack(event["turn_id"], played_ms=100)

        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=stt,
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_event=on_event,
        )
        controller_ref.append(controller)
        await controller.start()

        turn_task = controller.start_assistant_turn("Explain.")
        await asyncio.wait_for(speaking.wait(), timeout=2.0)
        for _ in range(12):
            await controller.handle_audio_up(pcm_20ms())
        await asyncio.wait_for(turn_task, timeout=2.0)

    assert "stt" in order and "prefill" in order
    assert order.index("stt") < order.index("prefill")


async def test_session_hello_headphones_flag_uses_100ms_barge_in_while_speaking():
    mode = load_modes()["system_design"]
    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 20)
        llm = FakeLLM(worker, responses=("First clause done. Second clause continues.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=10, chunk_delay_s=0.01)
        speaking = asyncio.Event()

        def on_event(event: dict) -> None:
            if event["type"] == "session.state" and event["state"] == "active_speaking":
                speaking.set()

        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.02),
            on_event=on_event,
        )
        controller.handle_hello({"type": "session.hello", "headphones": True})
        assert controller.echo_guard.headphones is True
        await controller.start()

        turn_task = controller.start_assistant_turn("Start.")
        await asyncio.wait_for(speaking.wait(), timeout=2.0)

        for _ in range(6):
            await controller.handle_audio_up(pcm_20ms())
        assert controller.state == SessionState.ACTIVE_SPEAKING

        await controller.handle_audio_up(pcm_20ms())
        await asyncio.wait_for(turn_task, timeout=2.0)

    assert controller.state == SessionState.ACTIVE_LISTENING
    assert any(e["type"] == "tts.stop" and e["reason"] == "barge_in" for e in controller.events)


async def test_controller_rechunks_20ms_frames_to_512_sample_windows_for_vad():
    mode = load_modes()["system_design"]
    seen_sizes: list[int] = []

    class RecordingVAD(FakeVAD):
        def speech_probability(self, pcm_16k: bytes) -> float:
            seen_sizes.append(len(pcm_16k))
            return super().speech_probability(pcm_16k)

    with GpuWorker() as worker:
        vad = RecordingVAD([0.1] * 10)
        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=FakeLLM(worker),
            tts=FakeTTS(worker),
        )
        await controller.start()
        for _ in range(8):
            await controller.handle_audio_up(pcm_20ms())

    assert seen_sizes == [1024, 1024, 1024, 1024, 1024]


@pytest.mark.parametrize(
    ("action", "expected_state"),
    [
        ("pause", SessionState.PAUSED),
        ("disconnect", SessionState.DISCONNECTED_GRACE),
        ("end", SessionState.ENDED),
    ],
)
async def test_cancel_honoured_when_turn_queued_behind_pending_kv_restore(
    action: str,
    expected_state: SessionState,
):
    mode = load_modes()["system_design"]
    clock_lock = threading.Condition()
    injected_now = [0.0]

    def blocking_sleep(seconds: float) -> None:
        target = injected_now[0] + seconds
        with clock_lock:
            while injected_now[0] < target:
                clock_lock.wait(timeout=0.05)

    def advance_injected(seconds: float) -> None:
        with clock_lock:
            injected_now[0] += seconds
            clock_lock.notify_all()

    class BlockingLLM(FakeLLM):
        def _emit_token_sync(self, token, delay_s, cancel_event):
            self.kv_state.append(token)
            blocking_sleep(10.0)
            return token

    with GpuWorker() as worker:
        llm = BlockingLLM(worker, responses=("Stalled.", "Should not run."))
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker),
            watchdogs=WatchdogConfig(llm_ttft_timeout_s=0.05),
        )
        await controller.start()
        try:
            await asyncio.wait_for(controller.run_assistant_turn("First."), timeout=2.0)
            assert controller.state == SessionState.ACTIVE_LISTENING
            turn2 = controller.start_assistant_turn("Second.")
            await asyncio.sleep(0)
            await asyncio.wait_for(getattr(controller, action)(), timeout=1.0)
            assert controller.state == expected_state
        finally:
            advance_injected(10.0)
        await asyncio.wait_for(turn2, timeout=2.0)
        await asyncio.wait_for(controller.wait_for_background(), timeout=2.0)

    assert controller.state == expected_state
    assert len(llm.calls) == 1
    assert [u for u in controller.utterances if u.speaker == "agent"] == []
    assert [u.text for u in controller.utterances if u.speaker == "user"] == ["First.", "Second."]
    assert controller.history == [
        {"role": "user", "content": "First."},
        {"role": "user", "content": "Second."},
    ]
    assert any(
        e["type"] == "transcript.final" and e["speaker"] == "user" and e["text"] == "Second."
        for e in controller.events
    )
    if action == "end":
        assert not controller.has_pending_tasks
        assert controller.kv_belief is None
    else:
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_raising_on_event_at_turn_start_does_not_strand_state_or_poison_wait():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    fail_thinking = [True]

    def on_event(event: dict) -> None:
        if fail_thinking[0] and event.get("state") == "active_thinking":
            raise ConnectionError("ws closed at turn start")

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Recovered reply.",))
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=clock,
            on_event=on_event,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()
        turn = controller.start_assistant_turn("Hello.")
        await asyncio.wait_for(turn, timeout=2.0)
        await controller.wait_for_turn()
        assert controller.state == SessionState.ACTIVE_LISTENING
        assert controller.history == [{"role": "user", "content": "Hello."}]

        fail_thinking[0] = False
        await controller.run_assistant_turn("Second try.")
        assert controller.state == SessionState.ACTIVE_LISTENING
        assert controller.utterances[-1].text == "Recovered reply."


async def test_raising_on_audio_down_at_synthesis_end_restores_kv_and_state():
    mode = load_modes()["system_design"]
    clock = FakeClock()

    def failing_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            raise ConnectionError("ws closed at end of turn")

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Should roll back.",))
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=2),
            clock=clock,
            on_audio_down=failing_audio_down,
        )
        await controller.start()
        turn = controller.start_assistant_turn("Hello.")
        await asyncio.wait_for(turn, timeout=2.0)
        await controller.wait_for_turn()

    assert controller.state == SessionState.ACTIVE_LISTENING
    assert controller.history == [{"role": "user", "content": "Hello."}]
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_raising_on_event_at_synthesis_end_does_not_strand_state_or_poison_wait():
    mode = load_modes()["system_design"]
    clock = FakeClock()

    def on_event(event: dict) -> None:
        if event["type"] == "transcript.final":
            raise ConnectionError("ws closed on transcript.final")

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Committed reply.",))
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=2),
            clock=clock,
            on_event=on_event,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()
        turn = controller.start_assistant_turn("Hello.")
        await asyncio.wait_for(turn, timeout=2.0)
        await controller.wait_for_turn()

    assert controller.state == SessionState.ACTIVE_LISTENING
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_raising_on_event_in_cancel_preserves_barge_in_buffer():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    speaking = asyncio.Event()

    def on_event(event: dict) -> None:
        if event["type"] == "session.state" and event["state"] == "active_speaking":
            speaking.set()
        elif event["type"] == "tts.stop":
            raise ConnectionError("ws closed on tts.stop")

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 8 + [0.1] * 24)
        final_stt = FakeFinalSTT(worker, transcripts=("Wait hold on.",))
        llm = FakeLLM(worker, responses=("First clause done. Second clause continues.", "Okay."))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=10, chunk_delay_s=0.01)
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("wait", "hold", "on")),
            final_stt=final_stt,
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.02),
            on_event=on_event,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()
        turn1 = controller.start_assistant_turn("Explain.")
        await asyncio.wait_for(speaking.wait(), timeout=2.0)

        for _ in range(12):
            await controller.handle_audio_up(pcm_20ms())
        await asyncio.wait_for(turn1, timeout=2.0)
        for _ in range(42):
            await controller.handle_audio_up(pcm_20ms())
        await controller.wait_for_turn()

    assert len(final_stt.calls) == 1
    assert len(final_stt.calls[0][0]) >= 7 * 1024
    assert any(u.speaker == "user" and u.text == "Wait hold on." for u in controller.utterances)


async def test_raising_on_event_in_fail_turn_restores_kv_and_state():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    fail_send = [False]

    def on_event(event: dict) -> None:
        if not fail_send[0]:
            return
        if event["type"] in ("tts.stop", "error"):
            raise ConnectionError("ws closed during fail_turn")
        if event["type"] == "session.state" and event["state"] == "active_listening":
            raise ConnectionError("ws closed on fail_turn state emit")

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("First ok.", "Will fail during tts."))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=1)
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_event=on_event,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()
        await controller.run_assistant_turn("First turn.")
        expected_kv = render_history(mode.system_prompt, controller.history)
        assert "".join(llm.kv_state) == expected_kv

        tts.fail_with = RuntimeError("tts boom")
        fail_send[0] = True
        turn = controller.start_assistant_turn("Trigger error.")
        await asyncio.wait_for(turn, timeout=2.0)
        await controller.wait_for_turn()

    assert controller.state == SessionState.ACTIVE_LISTENING
    assert any(e["type"] == "error" and e["code"] == "tts_error" for e in controller.events)
    assert {"role": "user", "content": "Trigger error."} in controller.history
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_failed_kv_restore_emits_error_and_rebuilds_kv_before_next_turn():
    mode = load_modes()["system_design"]
    clock = FakeClock()

    class FailRestoreOnceLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs) -> None:
            super().__init__(worker, **kwargs)
            self.fail_next_restore = False

        def _restore_sync(self, checkpoint) -> None:
            if self.fail_next_restore:
                self.fail_next_restore = False
                raise RuntimeError("kv restore failed")
            super()._restore_sync(checkpoint)

    with GpuWorker() as worker:
        llm = FailRestoreOnceLLM(
            worker,
            responses=("Turn one ok.", "Turn two broken.", "Turn three rebuilt."),
        )
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=1)
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()

        await controller.run_assistant_turn("One.")
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)

        llm.fail_next_restore = True
        await controller.run_assistant_turn("Two.")
        kv_errors = [
            e
            for e in controller.events
            if e["type"] == "error" and e["code"] == "kv_restore_failed"
        ]
        assert len(kv_errors) == 1

        await controller.run_assistant_turn("Three.")
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_failed_background_kv_restore_emits_error_and_rebuilds_kv_before_next_turn():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    clock_lock = threading.Condition()
    injected_now = [0.0]

    def blocking_sleep(seconds: float) -> None:
        target = injected_now[0] + seconds
        with clock_lock:
            while injected_now[0] < target:
                clock_lock.wait(timeout=0.05)

    def advance_injected(seconds: float) -> None:
        with clock_lock:
            injected_now[0] += seconds
            clock_lock.notify_all()

    class StallingRestoreFailLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs) -> None:
            super().__init__(worker, **kwargs)
            self.stall_next = False
            self.fail_next_restore = False

        def _emit_token_sync(self, token, delay_s, cancel_event):
            if self.stall_next:
                self.stall_next = False
                self.kv_state.append(token)
                blocking_sleep(10.0)
                return token
            return super()._emit_token_sync(token, delay_s, cancel_event)

        def _restore_sync(self, checkpoint) -> None:
            if self.fail_next_restore:
                self.fail_next_restore = False
                raise RuntimeError("background kv restore failed")
            super()._restore_sync(checkpoint)

    with GpuWorker() as worker:
        llm = StallingRestoreFailLLM(
            worker,
            responses=("Turn one ok.", "Stalled turn.", "Turn three rebuilt."),
        )
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=clock,
            watchdogs=WatchdogConfig(llm_ttft_timeout_s=0.05),
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()

        await controller.run_assistant_turn("One.")
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)

        llm.stall_next = True
        llm.fail_next_restore = True
        try:
            await asyncio.wait_for(controller.run_assistant_turn("Stall."), timeout=2.0)
        finally:
            advance_injected(10.0)
        await asyncio.wait_for(controller.wait_for_background(), timeout=2.0)
        assert "Stalled" not in "".join(llm.kv_state)
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)

        kv_errors = [
            e
            for e in controller.events
            if e["type"] == "error" and e["code"] == "kv_restore_failed"
        ]
        assert len(kv_errors) == 1

        await controller.run_assistant_turn("Three.")
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_natural_completion_without_client_ack_uses_end_of_turn_flag_and_timeout():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=50.0)
    eot_seen = asyncio.Event()

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            eot_seen.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("One two three four.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=25, chunk_delay_s=0.0)
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_audio_down=on_audio_down,
        )
        await controller.start()

        turn = controller.start_assistant_turn("Explain.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)
        assert not any(e["type"] == "tts.end" for e in controller.events)
        assert bool(controller.audio_down[-1].flags & FLAG_END_OF_TURN)
        assert controller.state == SessionState.ACTIVE_SPEAKING

        clock.advance(2.5)
        await asyncio.sleep(0.05)
        assert controller.state == SessionState.ACTIVE_SPEAKING

        clock.advance(0.6)
        await asyncio.wait_for(turn, timeout=2.0)

    assert controller.state == SessionState.ACTIVE_LISTENING
    assert controller.utterances[-1].status == "final"
    assert controller.utterances[-1].text == "One two three four."
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_natural_completion_accepts_early_playback_ack():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=50.0)
    eot_frame: list[AudioFrame] = []
    eot_seen = asyncio.Event()

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            eot_frame.append(frame)
            eot_seen.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("One two three four.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=50, chunk_delay_s=0.0)
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_audio_down=on_audio_down,
        )
        await controller.start()

        turn = controller.start_assistant_turn("Explain.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)
        assert controller.state == SessionState.ACTIVE_SPEAKING

        controller.submit_playback_ack(
            eot_frame[0].turn_id,
            played_ms=eot_frame[0].ts_ms,
            last_chunk_idx=eot_frame[0].seq,
            end_of_turn=True,
        )
        await asyncio.wait_for(turn, timeout=2.0)

    assert controller.state == SessionState.ACTIVE_LISTENING
    assert controller.utterances[-1].status == "final"
    assert controller.utterances[-1].text == "One two three four."
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_barge_in_during_playback_timeout_window_truncates():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=100.0)
    eot_seen = asyncio.Event()

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            eot_seen.set()

    with GpuWorker() as worker:
        ten_words = "one two three four five six seven eight nine ten"
        vad = FakeVAD([0.9] * 20)
        llm = FakeLLM(worker, responses=(ten_words,))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=50, chunk_delay_s=0.0)
        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.02),
            on_audio_down=on_audio_down,
        )
        await controller.start()

        turn = controller.start_assistant_turn("Explain.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)
        assert controller.state == SessionState.ACTIVE_SPEAKING
        clock.advance(3.0)

        for _ in range(12):
            await controller.handle_audio_up(pcm_20ms())
        await asyncio.wait_for(turn, timeout=2.0)

    assert controller.state == SessionState.ACTIVE_LISTENING
    agent_utt = [u for u in controller.utterances if u.speaker == "agent"][0]
    assert agent_utt.status == "interrupted"
    assert agent_utt.played_ms == 3000
    assert agent_utt.text == "one two three"
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_late_and_duplicate_acks_do_not_affect_following_turn():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=10.0)

    class FailStreamToggleLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs) -> None:
            super().__init__(worker, **kwargs)
            self.fail_stream_with: Exception | None = None

        def _emit_token_sync(self, token, delay_s, cancel_event):
            if self.fail_stream_with is not None:
                raise self.fail_stream_with
            return super()._emit_token_sync(token, delay_s, cancel_event)

    with GpuWorker() as worker:
        llm = FailStreamToggleLLM(
            worker,
            responses=(
                "First clause done. Second clause skipped.",
                "Will fail.",
                "One two three four five.",
                "Final turn ok.",
            ),
        )
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=50, chunk_delay_s=0.002)
        speaking = asyncio.Event()
        eot_seen = asyncio.Event()
        last_eot: list[AudioFrame] = []

        def on_event(event: dict) -> None:
            if event["type"] == "session.state" and event["state"] == "active_speaking":
                speaking.set()

        def on_audio_down(frame: AudioFrame) -> None:
            if frame.end_of_turn:
                last_eot.append(frame)
                eot_seen.set()

        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.02),
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        await controller.start()

        turn1 = controller.start_assistant_turn("One.")
        await asyncio.wait_for(speaking.wait(), timeout=2.0)
        clock.advance(0.3)
        await controller.trigger_barge_in()
        await asyncio.wait_for(turn1, timeout=2.0)
        first_turn_id = controller.utterances[-1].turn_id

        controller.submit_playback_ack(first_turn_id, played_ms=300, end_of_turn=True)
        controller.submit_playback_ack(first_turn_id, played_ms=300, end_of_turn=True)

        llm.fail_stream_with = RuntimeError("transient")
        await controller.run_assistant_turn("Two.")
        controller.submit_playback_ack(controller.turn_id, played_ms=0, end_of_turn=True)
        controller.submit_playback_ack(controller.turn_id + 1, played_ms=5000, end_of_turn=True)
        llm.fail_stream_with = None

        eot_seen.clear()
        turn3 = controller.start_assistant_turn("Three.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        assert controller.state == SessionState.ACTIVE_SPEAKING

        clock.advance(6.5)
        await asyncio.wait_for(turn3, timeout=2.0)
        assert controller.state == SessionState.ACTIVE_LISTENING
        assert controller.utterances[-1].status == "final"

        controller.submit_playback_ack(last_eot[-1].turn_id, played_ms=5000, end_of_turn=True)
        controller.submit_playback_ack(controller.turn_id + 1, played_ms=5000, end_of_turn=True)

        eot_seen.clear()
        turn4 = controller.start_assistant_turn("Four.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        assert controller.state == SessionState.ACTIVE_SPEAKING
        controller.submit_playback_ack(
            last_eot[-1].turn_id,
            played_ms=last_eot[-1].ts_ms,
            end_of_turn=True,
        )
        await asyncio.wait_for(turn4, timeout=2.0)
        assert controller.state == SessionState.ACTIVE_LISTENING
        assert controller.utterances[-1].text == "Final turn ok."


async def test_pause_flushes_in_progress_utterance_without_llm_turn_and_resets_buffers():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 6 + [0.9] * 5 + [0.1] * 24)
        final_stt = FakeFinalSTT(worker, transcripts=("Before pause.", "After resume."))
        llm = FakeLLM(worker, responses=("Reply to after resume.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=1)
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("before", "pause", "after", "resume")),
            final_stt=final_stt,
            llm=llm,
            tts=tts,
            clock=clock,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()

        for _ in range(10):
            await controller.handle_audio_up(pcm_20ms())
        await controller.pause()

        assert controller.state == SessionState.PAUSED
        assert len(llm.calls) == 0
        user_utts = [u for u in controller.utterances if u.speaker == "user"]
        assert len(user_utts) == 1
        assert user_utts[0].text == "Before pause."
        assert controller.history == [{"role": "user", "content": "Before pause."}]

        await controller.resume()
        for _ in range(47):
            await controller.handle_audio_up(pcm_20ms())
        await controller.wait_for_turn()

    assert len(final_stt.calls) == 2
    assert len(final_stt.calls[1][0]) == 27 * 1024
    user_utts = [u for u in controller.utterances if u.speaker == "user"]
    assert [u.text for u in user_utts] == ["Before pause.", "After resume."]
    assert len(llm.calls) == 1
    assert any("Before pause." in m["content"] for m in llm.calls[0])
    assert controller.history == [
        {"role": "user", "content": "Before pause."},
        {"role": "user", "content": "After resume."},
        {"role": "assistant", "content": "Reply to after resume."},
    ]
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_failed_kv_restore_keeps_full_and_interrupted_turn_in_history_and_context():
    mode = load_modes()["system_design"]

    class FailRestoreOnceLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs) -> None:
            super().__init__(worker, **kwargs)
            self.fail_next_restore = False

        def _restore_sync(self, checkpoint) -> None:
            if self.fail_next_restore:
                self.fail_next_restore = False
                raise RuntimeError("kv restore failed")
            super()._restore_sync(checkpoint)

    with GpuWorker() as worker:
        llm = FailRestoreOnceLLM(
            worker,
            responses=("Turn one ok.", "Turn two kept.", "Turn three sees two."),
        )
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=1)
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()

        await controller.run_assistant_turn("One.")
        llm.fail_next_restore = True
        await controller.run_assistant_turn("Two.")

        assert {"role": "user", "content": "Two."} in controller.history
        assert {"role": "assistant", "content": "Turn two kept."} in controller.history
        assert any(
            e["type"] == "transcript.final"
            and e["speaker"] == "agent"
            and e["status"] == "final"
            and e["text"] == "Turn two kept."
            for e in controller.events
        )
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)

        await controller.run_assistant_turn("Three.")
        assert {"role": "user", "content": "Two."} in llm.calls[2]
        assert {"role": "assistant", "content": "Turn two kept."} in llm.calls[2]
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)

    with GpuWorker() as worker:
        llm = FailRestoreOnceLLM(
            worker,
            responses=(
                "Turn one ok.",
                "First clause done. Second clause skipped.",
                "Turn three sees interrupted.",
            ),
            token_delay_s=0.002,
        )
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=5, chunk_delay_s=0.002)
        controller_ref = []
        chunk_18 = asyncio.Event()
        auto_ack = [True]

        def on_audio_down(frame: AudioFrame) -> None:
            if frame.end_of_turn and auto_ack[0]:
                controller_ref[0].submit_playback_ack(
                    frame.turn_id,
                    played_ms=frame.ts_ms,
                    last_chunk_idx=frame.seq,
                )
                return
            if frame.seq >= 18:
                chunk_18.set()

        def on_event(event: dict) -> None:
            if event["type"] == "tts.stop":
                controller_ref[0].submit_playback_ack(event["turn_id"], played_ms=300)

        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        controller_ref.append(controller)
        await controller.start()

        await controller.run_assistant_turn("One.")
        auto_ack[0] = False
        chunk_18.clear()
        llm.fail_next_restore = True
        t2 = controller.start_assistant_turn("Two.")
        await asyncio.wait_for(chunk_18.wait(), timeout=2.0)
        await controller.trigger_barge_in()
        await asyncio.wait_for(t2, timeout=2.0)

        assert {"role": "user", "content": "Two."} in controller.history
        assert {"role": "assistant", "content": "First clause done."} in controller.history
        assert any(
            e["type"] == "transcript.final"
            and e["speaker"] == "agent"
            and e["status"] == "interrupted"
            and e["text"] == "First clause done."
            and e["played_ms"] == 300
            for e in controller.events
        )
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)

        auto_ack[0] = True
        await controller.run_assistant_turn("Three.")
        assert {"role": "user", "content": "Two."} in llm.calls[2]
        assert {"role": "assistant", "content": "First clause done."} in llm.calls[2]
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_grace_expired_and_end_flush_pending_utterance_and_reset_buffers():
    mode = load_modes()["system_design"]

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 6 + [0.9] * 5 + [0.1] * 24)
        final_stt = FakeFinalSTT(worker, transcripts=("Before grace expiry.", "After resume."))
        llm = FakeLLM(worker, responses=("Reply after resume.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=1)
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("before", "grace", "after", "resume")),
            final_stt=final_stt,
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()

        for _ in range(10):
            await controller.handle_audio_up(pcm_20ms())
        await controller.disconnect()
        assert len(final_stt.calls) == 0

        await controller.grace_expired()
        assert controller.state == SessionState.PAUSED
        assert len(llm.calls) == 0
        user_utts = [u for u in controller.utterances if u.speaker == "user"]
        assert [u.text for u in user_utts] == ["Before grace expiry."]
        assert controller.history == [{"role": "user", "content": "Before grace expiry."}]

        await controller.resume()
        for _ in range(47):
            await controller.handle_audio_up(pcm_20ms())
        await controller.wait_for_turn()

        assert len(final_stt.calls) == 2
        assert len(final_stt.calls[1][0]) == 27 * 1024
        user_utts = [u for u in controller.utterances if u.speaker == "user"]
        assert [u.text for u in user_utts] == ["Before grace expiry.", "After resume."]
        assert any("Before grace expiry." in m["content"] for m in llm.calls[0])
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 10)
        final_stt = FakeFinalSTT(worker, transcripts=("Before end.",))
        llm = FakeLLM(worker, responses=("Should not run.",))
        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("before", "end")),
            final_stt=final_stt,
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
        )
        await controller.start()
        for _ in range(10):
            await controller.handle_audio_up(pcm_20ms())
        await controller.end()

        assert controller.state == SessionState.ENDED
        assert len(llm.calls) == 0
        assert len(final_stt.calls) == 1
        user_utts = [u for u in controller.utterances if u.speaker == "user"]
        assert [u.text for u in user_utts] == ["Before end."]
        assert controller.history == [{"role": "user", "content": "Before end."}]


async def test_playback_deadline_and_fallback_played_ms_follow_playhead():
    mode = load_modes()["system_design"]

    class ClockAdvancingTTS(FakeTTS):
        def __init__(self, worker: GpuWorker, clock: FakeClock, gap_s: float) -> None:
            super().__init__(worker, chunk_ms=20, chunks_per_word=50, chunk_delay_s=0.0)
            self._clock = clock
            self._gap_s = gap_s
            self._clause_count = 0

        async def synthesize(
            self,
            text: str,
            *,
            cancel_event: asyncio.Event,
            voice: str | None = None,
            speed: float | None = None,
        ):
            self._clause_count += 1
            if self._clause_count == 2:
                self._clock.advance(self._gap_s)
            async for chunk in super().synthesize(
                text, cancel_event=cancel_event, voice=voice, speed=speed
            ):
                yield chunk

    clock = FakeClock(now=0.0)
    eot_seen = asyncio.Event()

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            eot_seen.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Hello. one two three four five",))
        tts = ClockAdvancingTTS(worker, clock, gap_s=3.0)
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_audio_down=on_audio_down,
        )
        await controller.start()
        turn = controller.start_assistant_turn("Explain.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)

        clock.advance(4.9)
        await asyncio.sleep(0.05)
        assert controller.state == SessionState.ACTIVE_SPEAKING
        assert not turn.done()

        clock.advance(1.2)
        await asyncio.wait_for(turn, timeout=2.0)
        assert controller.state == SessionState.ACTIVE_LISTENING
        assert controller.utterances[-1].status == "final"

    clock2 = FakeClock(now=0.0)
    eot_seen2 = asyncio.Event()

    def on_audio_down2(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            eot_seen2.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Hello. one two three four five",))
        tts = ClockAdvancingTTS(worker, clock2, gap_s=3.0)
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock2,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.02),
            on_audio_down=on_audio_down2,
        )
        await controller.start()
        turn = controller.start_assistant_turn("Explain.")
        await asyncio.wait_for(eot_seen2.wait(), timeout=2.0)

        clock2.advance(1.0)
        await controller.trigger_barge_in()
        await asyncio.wait_for(turn, timeout=2.0)

        agent_utt = [u for u in controller.utterances if u.speaker == "agent"][0]
        assert agent_utt.status == "interrupted"
        assert agent_utt.played_ms == 2000
        assert agent_utt.text == "Hello. one"


@pytest.mark.parametrize("second_action", ["pause", "disconnect"])
async def test_second_cancel_does_not_overwrite_first_cancel(second_action: str):
    mode = load_modes()["system_design"]
    clock = FakeClock(now=10.0)
    enough_audio = asyncio.Event()
    stop_seen = asyncio.Event()
    stop_turn_ids: list[int] = []

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.seq >= 10:
            enough_audio.set()

    def on_event(event: dict) -> None:
        if event["type"] == "tts.stop":
            stop_turn_ids.append(event["turn_id"])
            stop_seen.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("one two three four five six seven eight nine ten",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=50, chunk_delay_s=0.005)
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=0.08),
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        await controller.start()

        turn = controller.start_assistant_turn("Count.")
        await asyncio.wait_for(enough_audio.wait(), timeout=2.0)
        clock.advance(0.1)

        barge_task = asyncio.create_task(controller.trigger_barge_in())
        await asyncio.wait_for(stop_seen.wait(), timeout=2.0)
        turn_id_after_barge = controller.turn_id

        clock.advance(0.1)
        second_task = asyncio.create_task(getattr(controller, second_action)())
        await asyncio.wait_for(asyncio.gather(barge_task, second_task, turn), timeout=2.0)

        stops = [e for e in controller.events if e["type"] == "tts.stop"]
        assert len(stops) == 1
        assert stops[0]["reason"] == "barge_in"
        assert controller.turn_id == turn_id_after_barge
        agent_utt = [u for u in controller.utterances if u.speaker == "agent"][0]
        assert agent_utt.played_ms == 100


async def test_barge_in_followed_by_disconnect_does_not_skip_barge_in_ack_wait():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=10.0)
    first_chunk_seen = asyncio.Event()
    stop_seen = asyncio.Event()
    stopped_turn_id: list[int] = []

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.seq == 0:
            first_chunk_seen.set()

    def on_event(event: dict) -> None:
        if event["type"] == "tts.stop":
            stopped_turn_id.append(event["turn_id"])
            stop_seen.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("one two three four five six seven eight nine ten",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=50, chunk_delay_s=0.0)
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=1.0, playback_end_slack_s=5.0),
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        await controller.start()

        turn = controller.start_assistant_turn("Count.")
        await asyncio.wait_for(first_chunk_seen.wait(), timeout=2.0)
        barge_task = asyncio.create_task(controller.trigger_barge_in())
        await asyncio.wait_for(stop_seen.wait(), timeout=2.0)

        clock.advance(5.0)
        disconnect_task = asyncio.create_task(controller.disconnect())
        await asyncio.sleep(0)
        assert controller.state == SessionState.DISCONNECTED_GRACE
        assert not turn.done()
        controller.submit_playback_ack(stopped_turn_id[0], played_ms=17)
        await asyncio.wait_for(asyncio.gather(barge_task, disconnect_task, turn), timeout=2.0)

        agent_utt = [u for u in controller.utterances if u.speaker == "agent"][0]
        assert agent_utt.played_ms == 17


async def test_failed_first_prefill_resets_before_retry():
    mode = load_modes()["system_design"]

    class HalfFillThenFailLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs) -> None:
            super().__init__(worker, **kwargs)
            self.fail_first = True

        def _prefill_sync(self, text: str, cancel_event: asyncio.Event | None) -> None:
            if self.fail_first:
                self.fail_first = False
                self.kv_state.append("HALF_FILLED ")
                raise RuntimeError("initial prefill failed")
            super()._prefill_sync(text, cancel_event)

    with GpuWorker() as worker:
        llm = HalfFillThenFailLLM(worker, responses=("Turn two succeeds.",))
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()

        await controller.run_assistant_turn("One.")
        assert controller.state == SessionState.ACTIVE_LISTENING
        assert controller.history == [{"role": "user", "content": "One."}]

        await controller.run_assistant_turn("Two.")
        assert controller.state == SessionState.ACTIVE_LISTENING
        assert "HALF_FILLED " not in "".join(llm.kv_state)
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


@pytest.mark.parametrize(
    ("action", "expected_state"),
    [("pause", SessionState.PAUSED), ("end", SessionState.ENDED)],
)
async def test_rebuild_prefill_accepts_cancel_event_for_pause_and_end(
    action: str,
    expected_state: SessionState,
):
    mode = load_modes()["system_design"]
    prefill_started = asyncio.Event()
    loop = asyncio.get_running_loop()

    class SlowInitialPrefillLLM(FakeLLM):
        def _prefill_sync(self, text: str, cancel_event: asyncio.Event | None) -> None:
            loop.call_soon_threadsafe(prefill_started.set)
            super()._prefill_sync(text, cancel_event)

    with GpuWorker() as worker:
        llm = SlowInitialPrefillLLM(worker, responses=("Never spoken.",), prefill_delay_s=5.0)
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
        )
        await controller.start()

        turn = controller.start_assistant_turn("Hello.")
        await asyncio.wait_for(prefill_started.wait(), timeout=2.0)
        await asyncio.wait_for(getattr(controller, action)(), timeout=0.5)
        await asyncio.wait_for(turn, timeout=0.5)
        assert controller.state == expected_state
        assert controller.history == [{"role": "user", "content": "Hello."}]
        assert controller.kv_belief is None
        if action == "pause":
            llm.prefill_delay_s = 0.0
            await controller.ensure_kv_synced()
            assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_raising_on_audio_down_cancels_workers_emits_stop_and_error_and_logs(
    caplog: pytest.LogCaptureFixture,
):
    mode = load_modes()["system_design"]
    llm_cancels: list[asyncio.Event] = []
    tts_cancels: list[asyncio.Event] = []

    class TrackingLLM(FakeLLM):
        async def stream(self, messages, *, max_tokens, cancel_event):
            llm_cancels.append(cancel_event)
            async for tok in super().stream(
                messages, max_tokens=max_tokens, cancel_event=cancel_event
            ):
                yield tok

    class TrackingTTS(FakeTTS):
        async def synthesize(self, text, *, cancel_event, voice=None, speed=None):
            tts_cancels.append(cancel_event)
            async for chunk in super().synthesize(
                text, cancel_event=cancel_event, voice=voice, speed=speed
            ):
                yield chunk

    def failing_audio_down(frame: AudioFrame) -> None:
        raise ConnectionError("ws send failed on audio chunk")

    with caplog.at_level(logging.ERROR), GpuWorker() as worker:
        llm = TrackingLLM(worker, responses=("First clause done. Second clause never sent.",))
        tts = TrackingTTS(worker, chunk_ms=20, chunks_per_word=10, chunk_delay_s=0.005)
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            on_audio_down=failing_audio_down,
        )
        await controller.start()
        await asyncio.wait_for(controller.run_assistant_turn("Hello."), timeout=2.0)

        assert controller.state == SessionState.ACTIVE_LISTENING
        assert len(llm_cancels) == 1 and llm_cancels[0].is_set()
        assert len(tts_cancels) == 1 and tts_cancels[0].is_set()
        assert len(controller.audio_down) == 1
        assert any(e["type"] == "tts.stop" for e in controller.events)
        assert any(e["type"] == "error" for e in controller.events)
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)
        assert any(r.exc_info is not None for r in caplog.records)


async def test_pause_always_emits_paused_even_when_final_stt_raises_in_flush(
    caplog: pytest.LogCaptureFixture,
):
    mode = load_modes()["system_design"]
    with caplog.at_level(logging.ERROR), GpuWorker() as worker:
        vad = FakeVAD([0.9] * 6 + [0.9] * 5 + [0.1] * 24)
        final_stt = FakeFinalSTT(
            worker,
            transcripts=("After resume.",),
            fail_with=RuntimeError("final stt crashed on pause"),
        )
        llm = FakeLLM(worker, responses=("Reply after resume.",))
        controller_ref: list[TurnController] = []
        controller = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("partial", "words", "after", "resume")),
            final_stt=final_stt,
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()

        for _ in range(10):
            await controller.handle_audio_up(pcm_20ms())
        await controller.pause()

        assert controller.state == SessionState.PAUSED
        assert any(
            e["type"] == "session.state" and e["state"] == "paused" for e in controller.events
        )
        assert [u for u in controller.utterances if u.speaker == "user"] == []
        assert any(r.exc_info is not None for r in caplog.records)

        final_stt.fail_with = None
        await controller.resume()
        for _ in range(47):
            await controller.handle_audio_up(pcm_20ms())
        await controller.wait_for_turn()
        user_utts = [u for u in controller.utterances if u.speaker == "user"]
        assert [u.text for u in user_utts] == ["After resume."]

    with caplog.at_level(logging.ERROR), GpuWorker() as worker:
        vad2 = FakeVAD([0.9] * 6 + [0.9] * 5 + [0.1] * 24)
        stt2 = FakeStreamingSTT(worker, words=("stale1", "stale2", "fresh"))
        final_stt2 = FakeFinalSTT(worker, transcripts=("Clean after finalize failure.",))
        llm2 = FakeLLM(worker, responses=("Reply.",))
        controller_ref2: list[TurnController] = []
        controller2 = TurnController(
            mode=mode,
            vad=vad2,
            streaming_stt=stt2,
            final_stt=final_stt2,
            llm=llm2,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_auto_ack(controller_ref2),
        )
        controller_ref2.append(controller2)
        await controller2.start()
        for _ in range(10):
            await controller2.handle_audio_up(pcm_20ms())
        stt2.fail_with = RuntimeError("streaming finalize failed on pause")
        await controller2.pause()
        stt2.fail_with = None
        assert controller2.state == SessionState.PAUSED
        assert (await stt2.finalize()).text == ""
        await controller2.resume()
        for _ in range(47):
            await controller2.handle_audio_up(pcm_20ms())
        await controller2.wait_for_turn()
        assert [u.text for u in controller2.utterances if u.speaker == "user"] == [
            "Clean after finalize failure."
        ]


async def test_playback_wait_on_real_clock_with_tiny_durations():
    mode = load_modes()["system_design"]
    eot_seen = asyncio.Event()

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            eot_seen.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Hello.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=2, chunk_delay_s=0.0)
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            watchdogs=WatchdogConfig(playback_end_slack_s=0.05),
            on_audio_down=on_audio_down,
        )
        await controller.start()
        turn = controller.start_assistant_turn("Hi.")
        await asyncio.wait_for(eot_seen.wait(), timeout=2.0)
        t0 = time.monotonic()
        assert controller.state == SessionState.ACTIVE_SPEAKING
        await asyncio.wait_for(turn, timeout=2.0)
        elapsed_s = time.monotonic() - t0

    assert 0.01 <= elapsed_s < 1.0
    assert controller.state == SessionState.ACTIVE_LISTENING
    assert controller.utterances[-1].status == "final"
    assert controller.utterances[-1].text == "Hello."
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, controller.history)


async def test_llm_inter_token_watchdog_recovers_and_repairs_kv():
    mode = load_modes()["system_design"]

    class SecondTokenStallLLM(FakeLLM):
        def __init__(self, worker: GpuWorker) -> None:
            super().__init__(
                worker,
                responses=("First second third.",),
                first_token_delay_s=0.0,
                token_delay_s=5.0,
            )

    with GpuWorker() as worker:
        llm = SecondTokenStallLLM(worker)
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker),
            clock=FakeClock(),
            watchdogs=WatchdogConfig(llm_ttft_timeout_s=2.0, llm_token_timeout_s=0.05),
        )
        await ctrl.start()
        await asyncio.wait_for(ctrl.run_assistant_turn("Go."), timeout=0.5)
        await asyncio.wait_for(ctrl.wait_for_background(), timeout=2.0)

    assert ctrl.state == SessionState.ACTIVE_LISTENING
    errors = [e for e in ctrl.events if e["type"] == "error"]
    assert len(errors) == 1
    assert errors[0]["code"] == "llm_timeout"
    assert errors[0]["recoverable"] is True
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_tts_chunk_watchdog_recovers_and_repairs_kv():
    mode = load_modes()["system_design"]
    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Hello world.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=2, chunk_delay_s=5.0)
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            watchdogs=WatchdogConfig(tts_chunk_timeout_s=0.05),
        )
        await ctrl.start()
        await asyncio.wait_for(ctrl.run_assistant_turn("Speak."), timeout=0.5)
        await asyncio.wait_for(ctrl.wait_for_background(), timeout=2.0)

    assert ctrl.state == SessionState.ACTIVE_LISTENING
    errors = [e for e in ctrl.events if e["type"] == "error"]
    assert len(errors) == 1
    assert errors[0]["code"] == "tts_timeout"
    assert errors[0]["recoverable"] is True
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_disconnect_as_first_cancel_during_speaking_uses_elapsed_fallback_without_stop():
    mode = load_modes()["system_design"]
    clock = FakeClock(now=10.0)
    enough_audio = asyncio.Event()

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.seq >= 18:
            enough_audio.set()

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("First clause done. Second clause skipped.",))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=5, chunk_delay_s=0.0)
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            watchdogs=WatchdogConfig(playback_ack_timeout_s=5.0, playback_end_slack_s=5.0),
            on_audio_down=on_audio_down,
        )
        await ctrl.start()
        t = ctrl.start_assistant_turn("Explain.")
        await asyncio.wait_for(enough_audio.wait(), timeout=2.0)
        clock.advance(0.3)
        await asyncio.wait_for(ctrl.disconnect(), timeout=0.5)
        await asyncio.wait_for(t, timeout=0.5)

    assert ctrl.state == SessionState.DISCONNECTED_GRACE
    assert [e for e in ctrl.events if e["type"] == "tts.stop"] == []
    agent_utts = [u for u in ctrl.utterances if u.speaker == "agent"]
    assert len(agent_utts) == 1
    assert agent_utts[0].status == "interrupted"
    assert agent_utts[0].played_ms == 300
    assert agent_utts[0].text == "First clause done."
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_disconnect_as_first_cancel_during_thinking_emits_no_stop_or_empty_utterance():
    mode = load_modes()["system_design"]
    stream_entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    class ThinkingLLM(FakeLLM):
        def _next_tokens_sync(self, messages: list[dict[str, str]]) -> list[str]:
            loop.call_soon_threadsafe(stream_entered.set)
            return super()._next_tokens_sync(messages)

    with GpuWorker() as worker:
        llm = ThinkingLLM(worker, responses=("Never spoken.",), first_token_delay_s=2.0)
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
        t = ctrl.start_assistant_turn("Think.")
        await asyncio.wait_for(stream_entered.wait(), timeout=2.0)
        await asyncio.wait_for(ctrl.disconnect(), timeout=0.5)
        await asyncio.wait_for(t, timeout=0.5)

    assert ctrl.state == SessionState.DISCONNECTED_GRACE
    assert [e for e in ctrl.events if e["type"] == "tts.stop"] == []
    assert [u for u in ctrl.utterances if u.speaker == "agent"] == []
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_vad_barge_in_during_thinking_cancels_turn_and_captures_user_speech():
    mode = load_modes()["system_design"]
    stream_entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    class ThinkingLLM(FakeLLM):
        def _next_tokens_sync(self, messages: list[dict[str, str]]) -> list[str]:
            loop.call_soon_threadsafe(stream_entered.set)
            return super()._next_tokens_sync(messages)

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4 + [0.1] * 24)
        llm = ThinkingLLM(
            worker, responses=("Never spoken.", "Second reply."), first_token_delay_s=2.0
        )
        final_stt = FakeFinalSTT(worker, transcripts=("Actually wait.",))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("actually", "wait")),
            final_stt=final_stt,
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        t1 = ctrl.start_assistant_turn("Initial question.")
        await asyncio.wait_for(stream_entered.wait(), timeout=2.0)
        llm.first_token_delay_s = 0.0
        for _ in range(46):
            await ctrl.handle_audio_up(pcm_20ms())
        await asyncio.wait_for(t1, timeout=2.0)
        await ctrl.wait_for_turn()

    assert [u.text for u in ctrl.utterances if u.speaker == "user"] == [
        "Initial question.",
        "Actually wait.",
    ]
    agent_utts = [u for u in ctrl.utterances if u.speaker == "agent"]
    assert len(agent_utts) == 1
    assert agent_utts[0].text == "Second reply."
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_post_turn_prefill_persistent_failure_leaves_unknown_belief_and_repairs_later():
    mode = load_modes()["system_design"]

    class FailNonSystemPrefillLLM(FakeLLM):
        def __init__(self, worker: GpuWorker, **kwargs) -> None:
            super().__init__(worker, **kwargs)
            self.fail_post_prefill = False

        def _prefill_sync(self, text: str, cancel_event: asyncio.Event | None) -> None:
            if self.fail_post_prefill:
                raise RuntimeError("persistent prefill failure")
            super()._prefill_sync(text, cancel_event)

    with GpuWorker() as worker:
        llm = FailNonSystemPrefillLLM(worker, responses=("Reply one.", "Reply two."))
        ctrl_ref: list[TurnController] = []

        def on_audio_down(frame: AudioFrame) -> None:
            if frame.end_of_turn:
                llm.fail_post_prefill = True
                ctrl_ref[0].submit_playback_ack(
                    frame.turn_id, played_ms=frame.ts_ms, last_chunk_idx=frame.seq
                )

        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=on_audio_down,
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        await ctrl.run_assistant_turn("Ask one.")
        assert ctrl.kv_belief is None

        llm.fail_post_prefill = False
        await ctrl.ensure_kv_synced()
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_toastmasters_listen_only_transcribes_and_records_history_without_llm_or_kv():
    mode = load_modes()["toastmasters"]
    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4 + [0.1] * 20)
        final_stt = FakeFinalSTT(worker, transcripts=("Fellow toastmasters ah welcome.",))
        llm = FakeLLM(worker, responses=("Should never speak.",))
        tts = FakeTTS(worker)
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("fellow", "toastmasters", "welcome")),
            final_stt=final_stt,
            llm=llm,
            tts=tts,
            clock=FakeClock(),
        )
        await ctrl.start()
        for _ in range(40):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.wait_for_turn()

    assert ctrl.state == SessionState.ACTIVE_LISTENING
    assert llm.calls == []
    assert llm.ops == []
    assert llm.kv_state == []
    assert tts.calls == []
    assert ctrl.history == [{"role": "user", "content": "Fellow toastmasters uh welcome."}]
    assert len(ctrl.utterances) == 1
    assert ctrl.utterances[0].speaker == "user"
    assert ctrl.utterances[0].text == "Fellow toastmasters uh welcome."
    assert any(
        e["type"] == "transcript.final"
        and e["speaker"] == "user"
        and e["text"] == "Fellow toastmasters uh welcome."
        for e in ctrl.events
    )


async def test_time_up_cancelled_mid_closing_line_keeps_time_up_pending_and_retries():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    timekeeper = Timekeeper(wrap_up_at_s=3300, target_s=3600, clock=clock)
    closing_chunk_seen = asyncio.Event()
    closing_started = [False]
    auto_ack = [False]

    class ClosingObservingTTS(FakeTTS):
        async def synthesize(
            self,
            text: str,
            *,
            cancel_event: asyncio.Event,
            voice: str | None = None,
            speed: float | None = None,
        ):
            if text == TIME_UP_CLOSING_LINE:
                closing_started[0] = True
            async for chunk in super().synthesize(
                text, cancel_event=cancel_event, voice=voice, speed=speed
            ):
                yield chunk

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("First answer.", "Second answer.", "Third answer."))
        tts = ClosingObservingTTS(worker, chunk_ms=20, chunks_per_word=5, chunk_delay_s=0.002)
        ctrl_ref: list[TurnController] = []

        def on_audio_down(frame: AudioFrame) -> None:
            if closing_started[0] and not frame.end_of_turn:
                closing_chunk_seen.set()
            if frame.end_of_turn and auto_ack[0]:
                ctrl_ref[0].submit_playback_ack(
                    frame.turn_id, played_ms=frame.ts_ms, last_chunk_idx=frame.seq
                )

        def on_event(ev: dict) -> None:
            if ev["type"] == "tts.stop":
                ctrl_ref[0].submit_playback_ack(ev["turn_id"], played_ms=100)

        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            timekeeper=timekeeper,
            clock=clock,
            on_event=on_event,
            on_audio_down=on_audio_down,
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()

        clock.advance(3600)
        t1 = ctrl.start_assistant_turn("Wrapping up.")
        await asyncio.wait_for(closing_chunk_seen.wait(), timeout=2.0)
        await ctrl.trigger_barge_in()
        await asyncio.wait_for(t1, timeout=2.0)

        auto_ack[0] = True
        await ctrl.run_assistant_turn("One more point.")
        await ctrl.run_assistant_turn("Final remark.")

    closing_calls = [c for c in tts.calls if c == TIME_UP_CLOSING_LINE]
    assert len(closing_calls) == 2
    assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_agent_text_streams_as_partials_clause_by_clause_before_final():
    mode = load_modes()["system_design"]
    events: list[dict] = []
    controller_ref: list[TurnController] = []
    with GpuWorker() as worker:
        controller = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=FakeLLM(worker, responses=("First point. Second point? Third.",)),
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=2),
            clock=FakeClock(),
            on_event=events.append,
            on_audio_down=make_auto_ack(controller_ref),
        )
        controller_ref.append(controller)
        await controller.start()
        await controller.run_assistant_turn("Go.")

    agent_events = [
        e for e in events if e.get("speaker") == "agent" and e["type"].startswith("transcript.")
    ]
    partials = [e["text"] for e in agent_events if e["type"] == "transcript.partial"]
    assert partials == [
        "First point.",
        "First point. Second point?",
        "First point. Second point? Third.",
    ]
    assert agent_events[-1]["type"] == "transcript.final"
    assert agent_events[-1]["text"] == "First point. Second point? Third."
    assert agent_events.index(agent_events[-1]) == len(partials)


async def test_system_design_vad_hangover_700ms_does_not_split_short_pauses():
    mode = load_modes()["system_design"]
    assert mode.vad_hangover_ms == 700
    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 4 + [0.1] * 16 + [0.9] * 4 + [0.1] * 24)
        final_stt = FakeFinalSTT(worker, transcripts=("First half then second half.",))
        llm = FakeLLM(worker, responses=("Got it.",))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("first", "half", "second", "half")),
            final_stt=final_stt,
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        for _ in range(78):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.wait_for_turn()

    assert len(final_stt.calls) == 1
    user_utts = [u for u in ctrl.utterances if u.speaker == "user"]
    assert [u.text for u in user_utts] == ["First half then second half."]


async def test_duplicate_user_and_agent_partials_are_suppressed_while_finals_always_sent():
    mode = load_modes()["system_design"]

    class RepeatingStreamingSTT(FakeStreamingSTT):
        def __init__(self, worker: GpuWorker) -> None:
            super().__init__(worker)
            self._count = 0

        def _feed_sync(self, pcm_16k: bytes, session_ms: int):
            self._count += 1
            text = "hello" if self._count <= 5 else "hello world"
            return type("P", (), {"text": text, "words": ()})()

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 6 + [0.1] * 24)
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=RepeatingStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker, transcripts=("hello world",)),
            llm=FakeLLM(worker, responses=("One clause.",)),
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        for _ in range(48):
            await ctrl.handle_audio_up(pcm_20ms())
        await ctrl.wait_for_turn()

        user_partials = [
            e["text"]
            for e in ctrl.events
            if e["type"] == "transcript.partial" and e["speaker"] == "user"
        ]
        assert user_partials == ["hello", "hello world"]
        user_finals = [
            e["text"]
            for e in ctrl.events
            if e["type"] == "transcript.final" and e["speaker"] == "user"
        ]
        assert user_finals == ["hello world"]

        from voice_agent.session.latency import TurnLatencyRecord
        from voice_agent.session.playback import TurnCancel
        from voice_agent.session.turn_context import TurnState

        before = len(ctrl.events)
        dummy = TurnState(99, 0, TurnCancel(), [], TurnLatencyRecord(turn_id=99))
        await ctrl._runner._emit_agent_partial(dummy, "Same text.")
        await ctrl._runner._emit_agent_partial(dummy, "Same text.")
        await ctrl._runner._emit_agent_partial(dummy, "Next text.")
        agent_partials = [
            e["text"]
            for e in ctrl.events[before:]
            if e["type"] == "transcript.partial" and e["speaker"] == "agent"
        ]
        assert agent_partials == ["Same text.", "Next text."]

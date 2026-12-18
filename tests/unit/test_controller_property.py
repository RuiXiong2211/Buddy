import asyncio
import random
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
from voice_agent.session.controller import TurnController, WatchdogConfig, render_history
from voice_agent.session.state import ACTIVE_STATES, SessionState

pytestmark = pytest.mark.unit

VALID_STATES = frozenset(SessionState)
PCM_20MS = b"\x00" * 640


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FaultyLLM(FakeLLM):
    def __init__(self, worker: GpuWorker, **kwargs: Any) -> None:
        super().__init__(worker, **kwargs)
        self.fail_stream_once = False
        self.fail_restore_once = False
        self.fail_prefill_once = False

    def _emit_token_sync(self, token, delay_s, cancel_event):
        if self.fail_stream_once:
            self.fail_stream_once = False
            raise RuntimeError("injected stream error")
        return super()._emit_token_sync(token, delay_s, cancel_event)

    def _restore_sync(self, checkpoint: Any) -> None:
        if self.fail_restore_once:
            self.fail_restore_once = False
            raise RuntimeError("injected restore error")
        super()._restore_sync(checkpoint)

    def _prefill_sync(self, text: str, cancel_event: asyncio.Event | None) -> None:
        if self.fail_prefill_once:
            self.fail_prefill_once = False
            self.kv_state.append("PARTIAL")
            raise RuntimeError("injected prefill error")
        super()._prefill_sync(text, cancel_event)


class ScriptedVAD(FakeVAD):
    def enqueue(self, probs: list[float]) -> None:
        self._probabilities.extend(probs)


def _clear_faults(
    llm: FaultyLLM,
    tts: FakeTTS,
    stt: FakeStreamingSTT,
    final_stt: FakeFinalSTT,
) -> None:
    llm.fail_with = None
    llm.fail_stream_once = False
    llm.fail_restore_once = False
    llm.fail_prefill_once = False
    tts.fail_with = None
    stt.fail_with = None
    final_stt.fail_with = None


async def _run_seed(seed: int, worker: GpuWorker, mode: Any) -> None:
    rng = random.Random(seed)
    clock = FakeClock()
    vad = ScriptedVAD()
    stt = FakeStreamingSTT(worker, words=tuple(f"w{i}" for i in range(40)))
    final_stt = FakeFinalSTT(
        worker, transcripts=tuple(f"user utterance {seed}_{i}" for i in range(40))
    )
    llm = FaultyLLM(
        worker,
        responses=tuple(f"First clause {i}. Second clause {i}." for i in range(40)),
    )
    tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=1, chunk_delay_s=0.0)
    last_eot: list[AudioFrame] = []
    auto_ack = [True]
    ctrl_ref: list[TurnController] = []

    def on_audio_down(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            last_eot.append(frame)
            if auto_ack[0]:
                ctrl_ref[0].submit_playback_ack(
                    frame.turn_id,
                    played_ms=frame.ts_ms,
                    last_chunk_idx=frame.seq,
                )

    ctrl = TurnController(
        mode=mode,
        vad=vad,
        streaming_stt=stt,
        final_stt=final_stt,
        llm=llm,
        tts=tts,
        clock=clock,
        watchdogs=WatchdogConfig(playback_ack_timeout_s=0.001, playback_end_slack_s=0.001),
        on_audio_down=on_audio_down,
    )
    ctrl_ref.append(ctrl)
    await ctrl.start()

    events_at_end: int | None = None
    audio_at_end: int | None = None
    step_count = rng.randint(8, 14)

    for step in range(step_count):
        if ctrl.state == SessionState.ENDED:
            action = rng.choice(["audio", "barge_in", "ack", "turn"])
            if action == "audio":
                vad.enqueue([0.9] * 4 + [0.1] * 24)
                await ctrl.handle_audio_up(PCM_20MS * 46)
            elif action == "barge_in":
                await ctrl.trigger_barge_in()
            elif action == "ack":
                ctrl.submit_playback_ack(ctrl.turn_id, played_ms=100, last_chunk_idx=1)
            else:
                await ctrl.run_assistant_turn(f"ignored {step}")
            assert events_at_end is not None and audio_at_end is not None
            assert len(ctrl.events) == events_at_end
            assert len(ctrl.audio_down) == audio_at_end
            assert not ctrl.has_pending_tasks
            continue

        fault = rng.choice(
            ["none", "none", "none", "stream", "restore", "prefill", "tts", "stt", "final_stt"]
        )
        if fault == "stream":
            llm.fail_stream_once = True
        elif fault == "restore":
            llm.fail_restore_once = True
        elif fault == "prefill":
            llm.fail_prefill_once = True
        elif fault == "tts":
            tts.fail_with = RuntimeError("injected tts")
        elif fault == "stt":
            stt.fail_with = RuntimeError("injected stt")
        elif fault == "final_stt":
            final_stt.fail_with = RuntimeError("injected final stt")

        if ctrl.state in ACTIVE_STATES:
            action = rng.choice(
                [
                    "voice_full",
                    "voice_partial",
                    "turn_ack",
                    "turn_barge_in",
                    "turn_cancel_task",
                    "queued_pause",
                    "pause",
                    "disconnect",
                    "end",
                ]
            )
            if action == "voice_full":
                auto_ack[0] = True
                vad.enqueue([0.9] * 4 + [0.1] * 24)
                for _ in range(46):
                    clock.advance(0.02)
                    await ctrl.handle_audio_up(PCM_20MS)
            elif action == "voice_partial":
                vad.enqueue([0.9] * 5)
                for _ in range(9):
                    clock.advance(0.02)
                    await ctrl.handle_audio_up(PCM_20MS)
            elif action == "turn_ack":
                auto_ack[0] = rng.choice([True, False])
                t = ctrl.start_assistant_turn(f"direct {seed}_{step}")
                if not auto_ack[0]:
                    await asyncio.sleep(0)
                    clock.advance(2.0)
                    if last_eot:
                        ctrl.submit_playback_ack(
                            last_eot[-1].turn_id,
                            played_ms=last_eot[-1].ts_ms,
                            last_chunk_idx=last_eot[-1].seq,
                            end_of_turn=rng.choice([True, False]),
                        )
                await t
            elif action == "turn_barge_in":
                auto_ack[0] = False
                t = ctrl.start_assistant_turn(f"barge {seed}_{step}")
                await asyncio.sleep(0)
                clock.advance(0.1)
                await ctrl.trigger_barge_in()
                await t
            elif action == "turn_cancel_task":
                auto_ack[0] = False
                t = ctrl.start_assistant_turn(f"cancel_task {seed}_{step}")
                await asyncio.sleep(0)
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
            elif action == "queued_pause":
                auto_ack[0] = False
                t1 = ctrl.start_assistant_turn(f"q1 {seed}_{step}")
                t2 = ctrl.start_assistant_turn(f"q2 {seed}_{step}")
                await asyncio.sleep(0)
                await ctrl.pause()
                assert t1.done() and t2.done()
            elif action == "pause":
                await ctrl.pause()
            elif action == "disconnect":
                await ctrl.disconnect()
            elif action == "end":
                await ctrl.end()
                events_at_end = len(ctrl.events)
                audio_at_end = len(ctrl.audio_down)
        elif ctrl.state == SessionState.PAUSED:
            action = rng.choice(["resume", "resume", "end"])
            if action == "resume":
                await ctrl.resume()
            else:
                await ctrl.end()
                events_at_end = len(ctrl.events)
                audio_at_end = len(ctrl.audio_down)
        elif ctrl.state == SessionState.DISCONNECTED_GRACE:
            action = rng.choice(["reconnect", "grace_expired", "end"])
            if action == "reconnect":
                await ctrl.reconnect()
            elif action == "grace_expired":
                await ctrl.grace_expired()
            else:
                await ctrl.end()
                events_at_end = len(ctrl.events)
                audio_at_end = len(ctrl.audio_down)

        _clear_faults(llm, tts, stt, final_stt)
        auto_ack[0] = True
        clock.advance(2.0)
        await ctrl.wait_for_turn()
        await ctrl.wait_for_background()

        assert not ctrl.has_pending_tasks
        assert ctrl.state in VALID_STATES
        user_utts = [u.text for u in ctrl.utterances if u.speaker == "user"]
        user_hist = [m["content"] for m in ctrl.history if m["role"] == "user"]
        assert user_utts == user_hist
        assert all(
            u.text or (u.played_ms is not None and u.played_ms > 0)
            for u in ctrl.utterances
            if u.speaker == "agent"
        )

        expected_kv = render_history(mode.system_prompt, ctrl.history)
        if ctrl.kv_belief is not None:
            assert expected_kv.startswith(ctrl.kv_belief)
            assert "".join(llm.kv_state) == ctrl.kv_belief

        if ctrl.state != SessionState.ENDED:
            assert await ctrl.ensure_kv_synced()
            assert ctrl.kv_belief == expected_kv
            assert "".join(llm.kv_state) == expected_kv

    await ctrl.close()
    assert not ctrl.has_pending_tasks


async def test_controller_property_300_seeded_random_sessions():
    mode = load_modes()["system_design"]
    with GpuWorker() as worker:
        for seed in range(300):
            await _run_seed(seed, worker, mode)

import json
from collections.abc import Mapping, Sequence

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
from voice_agent.session.controller import WRAP_UP_INSTRUCTION, TurnController
from voice_agent.session.latency import TurnLatencyLogger
from voice_agent.session.timekeeper import Timekeeper

pytestmark = pytest.mark.unit


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def qwen_like_render(messages: Sequence[Mapping[str, str]]) -> str:
    return "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)


def make_auto_ack(controller_ref: list[TurnController]):
    def on_audio(frame: AudioFrame) -> None:
        if frame.end_of_turn:
            controller_ref[0].submit_playback_ack(
                frame.turn_id, frame.ts_ms, last_chunk_idx=frame.seq
            )

    return on_audio


async def test_template_renderer_wrap_up_never_leaks_into_history_kv_or_system_prefix():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    timekeeper = Timekeeper(wrap_up_at_s=3300, target_s=3600, clock=clock)
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=("First reply.", "Wrap up summary request.", "Final acknowledgement."),
            renderer=qwen_like_render,
            simulate_stream_prefill=True,
        )
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            timekeeper=timekeeper,
            clock=clock,
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()

        await ctrl.run_assistant_turn("Turn one input.")
        expected_1 = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert "".join(llm.kv_state) == expected_1
        assert ctrl.kv_belief == expected_1

        clock.advance(3300.0)
        await ctrl.run_assistant_turn("Turn two input.")

        assert WRAP_UP_INSTRUCTION not in llm.calls[1][0]["content"]
        assert WRAP_UP_INSTRUCTION in llm.calls[1][-1]["content"]
        assert not any(op == "stream_reset_prefill" for op, _ in llm.ops)
        assert all(WRAP_UP_INSTRUCTION not in m["content"] for m in ctrl.history)
        expected_2 = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert WRAP_UP_INSTRUCTION not in expected_2
        assert ctrl.kv_belief == expected_2
        assert "".join(llm.kv_state) == expected_2

        await ctrl.run_assistant_turn("Turn three input.")
        assert WRAP_UP_INSTRUCTION not in llm.calls[2][0]["content"]
        assert WRAP_UP_INSTRUCTION not in llm.calls[2][-1]["content"]
        expected_3 = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert ctrl.kv_belief == expected_3
        assert "".join(llm.kv_state) == expected_3


async def test_template_renderer_failed_wrap_up_turn_keeps_kv_canonical_without_wrap_up():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    timekeeper = Timekeeper(wrap_up_at_s=3300, target_s=3600, clock=clock)

    class FailOnceLLM(FakeLLM):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._should_fail = True

        def _emit_token_sync(self, token, delay_s, cancel_event):
            if self._should_fail:
                self._should_fail = False
                raise RuntimeError("transient generation error")
            return super()._emit_token_sync(token, delay_s, cancel_event)

    with GpuWorker() as worker:
        llm = FailOnceLLM(
            worker,
            responses=("Failed reply.", "Retry reply."),
            renderer=qwen_like_render,
            simulate_stream_prefill=True,
        )
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            timekeeper=timekeeper,
            clock=clock,
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        clock.advance(3300.0)

        await ctrl.run_assistant_turn("User before failure.")
        await ctrl.wait_for_background()
        expected_after_fail = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert WRAP_UP_INSTRUCTION not in expected_after_fail
        assert ctrl.kv_belief == expected_after_fail
        assert "".join(llm.kv_state) == expected_after_fail

        await ctrl.run_assistant_turn("User retry.")
        assert WRAP_UP_INSTRUCTION in llm.calls[1][-1]["content"]
        expected_final = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert WRAP_UP_INSTRUCTION not in expected_final
        assert ctrl.kv_belief == expected_final
        assert "".join(llm.kv_state) == expected_final


async def test_turn_latency_logger_records_all_stages_with_injectable_clock(tmp_path):
    mode = load_modes()["system_design"]
    clock = FakeClock(start=10.0)
    log_path = tmp_path / "latency.jsonl"
    latency_logger = TurnLatencyLogger(log_path, session_id="sess-1")

    class SteppingFinalSTT(FakeFinalSTT):
        def _transcribe_sync(self, pcm_16k, hotwords):
            clock.advance(0.15)
            return super()._transcribe_sync(pcm_16k, hotwords)

    class SteppingLLM(FakeLLM):
        def _emit_token_sync(self, token, delay_s, cancel_event):
            clock.advance(0.05)
            return super()._emit_token_sync(token, delay_s, cancel_event)

    class SteppingTTS(FakeTTS):
        def _synth_chunk_sync(self, cancel_event):
            clock.advance(0.04)
            return super()._synth_chunk_sync(cancel_event)

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 5 + [0.1] * 24)
        ctrl_ref: list[TurnController] = []

        def on_audio(frame: AudioFrame) -> None:
            if not frame.end_of_turn and frame.seq == 0:
                clock.advance(0.01)
            if frame.end_of_turn:
                ctrl_ref[0].submit_playback_ack(
                    frame.turn_id, frame.ts_ms, last_chunk_idx=frame.seq
                )

        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("hello",)),
            final_stt=SteppingFinalSTT(worker, transcripts=("Hello interviewer.",)),
            llm=SteppingLLM(worker, responses=("Good point.",)),
            tts=SteppingTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=clock,
            on_audio_down=on_audio,
            on_turn_latency=latency_logger.record,
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        for _ in range(48):
            await ctrl.handle_audio_up(b"\x00" * 640)
        await ctrl.wait_for_turn()

    assert len(latency_logger.records) == 1
    rec = latency_logger.records[0]
    assert rec.status == "final"
    assert rec.end_of_speech_s == pytest.approx(10.0)
    assert rec.final_stt_done_s == pytest.approx(10.15)
    assert rec.llm_first_token_s == pytest.approx(10.20)
    assert rec.first_clause_ready_s == pytest.approx(10.25)
    assert rec.tts_first_audio_s == pytest.approx(10.29)
    assert rec.first_audio_down_sent_s == pytest.approx(10.30)
    assert rec.end_of_speech_to_first_audio_ms == pytest.approx(300.0)

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["session_id"] == "sess-1"
    assert row["end_of_speech_to_first_audio_ms"] == pytest.approx(300.0)
    assert row["stt_final_ms"] == pytest.approx(150.0)


async def test_speech_input_falls_back_to_streaming_transcript_when_final_stt_returns_empty():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 5 + [0.1] * 24)
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("ah", "kafka")),
            final_stt=FakeFinalSTT(worker, transcripts=("",)),
            llm=FakeLLM(worker, responses=("Got it.",)),
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=clock,
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        for _ in range(48):
            await ctrl.handle_audio_up(b"\x00" * 640)
        await ctrl.wait_for_turn()

    user_utts = [u for u in ctrl.utterances if u.speaker == "user"]
    assert [u.text for u in user_utts] == ["uh kafka"]


async def test_opening_turn_latency_record_marks_opening_and_null_user_fields(tmp_path):
    mode = load_modes()["system_design"]
    clock = FakeClock(start=25.0)
    log_path = tmp_path / "opening-latency.jsonl"
    latency_logger = TurnLatencyLogger(log_path, session_id="sess-open")

    class SteppingLLM(FakeLLM):
        def _emit_token_sync(self, token, delay_s, cancel_event):
            clock.advance(0.05)
            return super()._emit_token_sync(token, delay_s, cancel_event)

    class SteppingTTS(FakeTTS):
        def _synth_chunk_sync(self, cancel_event):
            clock.advance(0.03)
            return super()._synth_chunk_sync(cancel_event)

    with GpuWorker() as worker:
        ctrl_ref: list[TurnController] = []

        def on_audio(frame: AudioFrame) -> None:
            if not frame.end_of_turn and frame.seq == 0:
                clock.advance(0.01)
            if frame.end_of_turn:
                ctrl_ref[0].submit_playback_ack(
                    frame.turn_id, frame.ts_ms, last_chunk_idx=frame.seq
                )

        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=SteppingLLM(worker, responses=("Design a queue.",)),
            tts=SteppingTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=clock,
            on_audio_down=on_audio,
            on_turn_latency=latency_logger.record,
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        task = ctrl.start_opening_turn()
        assert task is not None
        await task

    assert len(latency_logger.records) == 1
    rec = latency_logger.records[0]
    assert rec.opening is True
    assert rec.status == "final"
    assert rec.end_of_speech_s is None
    assert rec.final_stt_done_s is None
    assert rec.end_of_speech_to_first_audio_ms is None
    assert rec.llm_first_token_s is not None
    assert rec.first_clause_ready_s is not None
    assert rec.tts_first_audio_s is not None
    assert rec.first_audio_down_sent_s is not None

    row = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert row["opening"] is True
    assert row["end_of_speech_s"] is None
    assert row["final_stt_done_s"] is None
    assert row["end_of_speech_to_first_audio_ms"] is None
    assert row["stt_final_ms"] is None
    assert row["llm_ttft_ms"] is None
    assert row["first_clause_ms"] is not None
    assert row["tts_first_chunk_ms"] is not None
    assert row["audio_send_ms"] is not None

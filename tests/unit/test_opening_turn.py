import asyncio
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
from voice_agent.session import controller as controller_mod
from voice_agent.session.controller import (
    WRAP_UP_INSTRUCTION,
    TurnController,
    render_history,
)
from voice_agent.session.playback import WatchdogConfig
from voice_agent.session.state import SessionState
from voice_agent.session.timekeeper import Timekeeper

pytestmark = pytest.mark.unit


class FakeClock:
    def __init__(self, start: float = 10.0) -> None:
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


def pcm_20ms() -> bytes:
    return b"\x00" * 640


async def test_opening_turn_spoken_committed_as_only_history_item_and_ephemeral_absent():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    timekeeper = Timekeeper(wrap_up_at_s=3300, target_s=3600, clock=clock)
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=(
                "Design a URL shortener. Please begin whenever you are ready.",
                "Good framing. What APIs would you expose first?",
                "Let's summarize the biggest risk.",
            ),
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
        clock.advance(5.0)
        task = ctrl.start_opening_turn()
        assert task is not None
        await task

        assert ctrl.state == SessionState.ACTIVE_LISTENING
        opening_prompt = controller_mod.OPENING_USER_PROMPT
        assert len(llm.calls) == 1
        assert llm.calls[0][0] == {"role": "system", "content": mode.system_prompt}
        assert llm.calls[0][1] == {"role": "user", "content": opening_prompt}

        opening_text = "Design a URL shortener. Please begin whenever you are ready."
        assert ctrl.history == [{"role": "assistant", "content": opening_text}]
        assert len(ctrl.utterances) == 1
        assert ctrl.utterances[0].speaker == "agent"
        assert ctrl.utterances[0].status == "final"
        assert ctrl.utterances[0].text == opening_text

        partials = [e for e in ctrl.events if e["type"] == "transcript.partial"]
        assert len(partials) == 2
        assert all(p["speaker"] == "agent" for p in partials)
        assert partials[0]["text"] == "Design a URL shortener."
        assert partials[1]["text"] == opening_text

        finals = [e for e in ctrl.events if e["type"] == "transcript.final"]
        assert len(finals) == 1
        assert finals[0]["speaker"] == "agent"
        assert finals[0]["text"] == opening_text

        assert all(opening_prompt not in str(e) for e in ctrl.events)
        assert all(opening_prompt not in m["content"] for m in ctrl.history)
        assert all(opening_prompt not in u.text for u in ctrl.utterances)
        assert ctrl.kv_belief is not None
        assert opening_prompt not in ctrl.kv_belief
        assert opening_prompt not in "".join(llm.kv_state)

        expected_open = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert ctrl.kv_belief == expected_open
        assert "".join(llm.kv_state) == expected_open
        assert not any(op == "stream_reset_prefill" for op, _ in llm.ops)
        assert any(not f.end_of_turn for f in ctrl.audio_down)
        assert any(f.end_of_turn for f in ctrl.audio_down)

        await ctrl.run_assistant_turn("I would start with create and redirect endpoints.")
        expected_after_user = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert [m["role"] for m in ctrl.history] == ["assistant", "user", "assistant"]
        assert ctrl.kv_belief == expected_after_user
        assert "".join(llm.kv_state) == expected_after_user
        assert not any(op == "stream_reset_prefill" for op, _ in llm.ops)

        clock.advance(3295.0)
        await ctrl.run_assistant_turn("Here is my scaling plan.")
        assert WRAP_UP_INSTRUCTION in llm.calls[2][-1]["content"]
        assert any(e["type"] == "timer.signal" and e["signal"] == "wrap_up" for e in ctrl.events)


async def test_opening_turn_barge_in_commits_heard_prefix_and_canonical_kv():
    mode = load_modes()["system_design"]
    clock = FakeClock()
    enough_chunks = asyncio.Event()
    sent_count = 0
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=(
                "Design a rate limiter. Start with core entities and APIs.",
                "Great, tell me about the endpoints.",
            ),
            renderer=qwen_like_render,
            simulate_stream_prefill=True,
        )
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=4, chunk_delay_s=0.002)
        ctrl_ref: list[TurnController] = []

        def on_audio(frame: AudioFrame) -> None:
            nonlocal sent_count
            if not frame.end_of_turn and frame.turn_id == 1:
                sent_count += 1
                if sent_count >= 20:
                    enough_chunks.set()
            if frame.end_of_turn and frame.turn_id != 1:
                ctrl_ref[0].submit_playback_ack(
                    frame.turn_id, frame.ts_ms, last_chunk_idx=frame.seq
                )

        def on_event(ev: dict) -> None:
            if ev["type"] == "tts.stop" and ev["turn_id"] == 1:
                ctrl_ref[0].submit_playback_ack(1, 320, last_chunk_idx=15)

        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_event=on_event,
            on_audio_down=on_audio,
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        task = ctrl.start_opening_turn()
        assert task is not None
        await asyncio.wait_for(enough_chunks.wait(), timeout=2.0)
        await ctrl.trigger_barge_in()
        await asyncio.wait_for(task, timeout=2.0)

        assert len(ctrl.history) == 1
        assert ctrl.history[0]["role"] == "assistant"
        heard = ctrl.history[0]["content"]
        assert heard
        assert heard != "Design a rate limiter. Start with core entities and APIs."
        assert "Design a rate limiter. Start with core entities and APIs.".startswith(heard)
        assert ctrl.utterances[0].status == "interrupted"
        assert ctrl.utterances[0].played_ms == 320
        assert controller_mod.OPENING_USER_PROMPT not in "".join(llm.kv_state)

        expected = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert ctrl.kv_belief == expected
        assert "".join(llm.kv_state) == expected

        tts.chunk_delay_s = 0.0
        await ctrl.run_assistant_turn("Let me start with the API.")
        expected_2 = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert [m["role"] for m in ctrl.history] == ["assistant", "user", "assistant"]
        assert ctrl.kv_belief == expected_2
        assert "".join(llm.kv_state) == expected_2


async def test_opening_turn_cancel_before_audio_commits_nothing_and_no_retry():
    mode = load_modes()["system_design"]
    stream_entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    class ThinkingLLM(FakeLLM):
        def _next_tokens_sync(self, messages: list[dict[str, str]]) -> list[str]:
            loop.call_soon_threadsafe(stream_entered.set)
            return super()._next_tokens_sync(messages)

    with GpuWorker() as worker:
        llm = ThinkingLLM(worker, responses=("Never heard.",), first_token_delay_s=2.0)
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
        task = ctrl.start_opening_turn()
        assert task is not None
        await asyncio.wait_for(stream_entered.wait(), timeout=2.0)
        await ctrl.trigger_barge_in()
        await asyncio.wait_for(task, timeout=2.0)

        assert ctrl.state == SessionState.ACTIVE_LISTENING
        assert ctrl.audio_down == []
        assert ctrl.history == []
        assert ctrl.utterances == []
        assert [e for e in ctrl.events if e["type"] == "transcript.final"] == []
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, [])
        assert ctrl.kv_belief == render_history(mode.system_prompt, [])
        assert ctrl.start_opening_turn() is None


async def test_user_talking_before_opening_begins_cancels_cleanly_without_stale_audio():
    mode = load_modes()["system_design"]
    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 5 + [0.1] * 24)
        llm = FakeLLM(worker, responses=("User turn reply.",))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("i", "will", "start")),
            final_stt=FakeFinalSTT(worker, transcripts=("I will start now.",)),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        opening_task = ctrl.start_opening_turn()
        assert opening_task is not None
        for _ in range(48):
            await ctrl.handle_audio_up(pcm_20ms())
        await asyncio.wait_for(opening_task, timeout=2.0)
        await ctrl.wait_for_turn()

        assert len(llm.calls) == 1
        assert llm.calls[0][-1] == {"role": "user", "content": "I will start now."}
        assert ctrl.history == [
            {"role": "user", "content": "I will start now."},
            {"role": "assistant", "content": "User turn reply."},
        ]
        assert all(f.turn_id == 1 for f in ctrl.audio_down)
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)

    stream_entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    class SlowOpeningLLM(FakeLLM):
        def _next_tokens_sync(self, messages: list[dict[str, str]]) -> list[str]:
            if len(self.calls) == 0:
                loop.call_soon_threadsafe(stream_entered.set)
            return super()._next_tokens_sync(messages)

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 5 + [0.1] * 24)
        llm = SlowOpeningLLM(
            worker,
            responses=("Cancelled opening.", "Reply after user spoke."),
            first_token_delay_s=2.0,
        )
        ctrl_ref = []
        ctrl = TurnController(
            mode=mode,
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("let", "me", "start")),
            final_stt=FakeFinalSTT(worker, transcripts=("Let me start.",)),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        await ctrl.handle_audio_up(b"\x00" * 1024)
        opening_task = ctrl.start_opening_turn()
        assert opening_task is not None
        await asyncio.wait_for(stream_entered.wait(), timeout=2.0)
        llm.first_token_delay_s = 0.0
        for _ in range(48):
            await ctrl.handle_audio_up(pcm_20ms())
        await asyncio.wait_for(opening_task, timeout=2.0)
        await ctrl.wait_for_turn()

        assert ctrl.history == [
            {"role": "user", "content": "Let me start."},
            {"role": "assistant", "content": "Reply after user spoke."},
        ]
        assert all(f.turn_id != 1 for f in ctrl.audio_down)
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_opening_turn_llm_failure_and_tts_failure_recover_with_one_error_and_no_retry():
    mode = load_modes()["system_design"]

    class FailFirstStreamLLM(FakeLLM):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._should_fail = True

        def _emit_token_sync(self, token, delay_s, cancel_event):
            if self._should_fail:
                self._should_fail = False
                raise RuntimeError("opening llm failed")
            return super()._emit_token_sync(token, delay_s, cancel_event)

    with GpuWorker() as worker:
        llm = FailFirstStreamLLM(worker, responses=("Broken.", "Recovered reply."))
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            watchdogs=WatchdogConfig(),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        task = ctrl.start_opening_turn()
        assert task is not None
        await task

        assert ctrl.state == SessionState.ACTIVE_LISTENING
        errors = [e for e in ctrl.events if e["type"] == "error"]
        assert len(errors) == 1
        assert errors[0]["code"] == "llm_error"
        assert errors[0]["recoverable"] is True
        assert ctrl.history == []
        assert ctrl.utterances == []
        assert len(llm.calls) == 1
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, [])
        assert ctrl.start_opening_turn() is None

        await ctrl.run_assistant_turn("Candidate speaks after llm failure.")
        assert [m["role"] for m in ctrl.history] == ["user", "assistant"]
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)

    with GpuWorker() as worker:
        llm = FakeLLM(worker, responses=("Opening text.", "Recovered after tts."))
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=1, fail_with=RuntimeError("tts boom"))
        ctrl_ref = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        task = ctrl.start_opening_turn()
        assert task is not None
        await task

        assert ctrl.state == SessionState.ACTIVE_LISTENING
        errors = [e for e in ctrl.events if e["type"] == "error"]
        assert len(errors) == 1
        assert errors[0]["code"] == "tts_error"
        assert errors[0]["recoverable"] is True
        assert ctrl.history == []
        assert ctrl.utterances == []
        assert len(llm.calls) == 1
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, [])
        assert ctrl.start_opening_turn() is None

        tts.fail_with = None
        await ctrl.run_assistant_turn("Candidate speaks after tts failure.")
        assert [m["role"] for m in ctrl.history] == ["user", "assistant"]
        assert "".join(llm.kv_state) == render_history(mode.system_prompt, ctrl.history)


async def test_opening_turn_second_call_is_noop_and_respects_mode_and_nonempty_history():
    modes = load_modes()

    with GpuWorker() as worker:
        llm_tm = FakeLLM(worker, responses=("Should not run.",))
        ctrl_tm = TurnController(
            mode=modes["toastmasters"],
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm_tm,
            tts=FakeTTS(worker),
            clock=FakeClock(),
        )
        await ctrl_tm.start()
        assert ctrl_tm.start_opening_turn() is None
        assert llm_tm.calls == []

    with GpuWorker() as worker:
        llm_sd = FakeLLM(worker, responses=("Opening once.", "Never second."))
        ctrl_ref: list[TurnController] = []
        ctrl_sd = TurnController(
            mode=modes["system_design"],
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm_sd,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl_sd)
        assert ctrl_sd.start_opening_turn() is None
        await ctrl_sd.start()
        first = ctrl_sd.start_opening_turn()
        assert first is not None
        assert ctrl_sd.start_opening_turn() is None
        await first
        assert ctrl_sd.start_opening_turn() is None
        assert len(llm_sd.calls) == 1

    with GpuWorker() as worker:
        vad = FakeVAD([0.9] * 5)
        llm_hist = FakeLLM(worker, responses=("Should not open.",))
        ctrl_hist = TurnController(
            mode=modes["system_design"],
            vad=vad,
            streaming_stt=FakeStreamingSTT(worker, words=("already", "spoke")),
            final_stt=FakeFinalSTT(worker, transcripts=("Already spoke.",)),
            llm=llm_hist,
            tts=FakeTTS(worker),
            clock=FakeClock(),
        )
        await ctrl_hist.start()
        for _ in range(10):
            await ctrl_hist.handle_audio_up(pcm_20ms())
        await ctrl_hist.pause()
        assert len(ctrl_hist.history) == 1
        assert ctrl_hist.start_opening_turn() is None
        await ctrl_hist.resume()
        assert ctrl_hist.start_opening_turn() is None
        assert llm_hist.calls == []


def test_opening_prompt_instructs_natural_greeting_without_meta_talk():
    prompt = controller_mod.OPENING_USER_PROMPT
    assert prompt != "Begin the interview now."
    assert "greet" in prompt.lower()
    assert "question" in prompt.lower()
    assert "ready" in prompt.lower() or "readiness" in prompt.lower()
    sd_prompt = load_modes()["system_design"].system_prompt.lower()
    assert "greeting" in sd_prompt
    assert "do not announce stages" in sd_prompt


async def test_opening_turn_uses_opening_watchdog_timeout_for_cold_prefill():
    defaults = WatchdogConfig()
    assert defaults.opening_llm_ttft_timeout_s == 30.0
    assert defaults.opening_tts_chunk_timeout_s == 15.0

    mode = load_modes()["system_design"]
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=("Hello, let's design a URL shortener. Where would you start?",),
            first_token_delay_s=0.12,
        )
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            watchdogs=WatchdogConfig(llm_ttft_timeout_s=0.05, opening_llm_ttft_timeout_s=1.0),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        task = ctrl.start_opening_turn()
        assert task is not None
        await task

        assert len(llm.calls) == 1
        assert [e for e in ctrl.events if e["type"] == "error"] == []
        assert len(ctrl.history) == 1
        assert ctrl.history[0]["role"] == "assistant"


async def test_opening_turn_retries_once_after_llm_timeout_and_succeeds():
    mode = load_modes()["system_design"]

    class StallOnceLLM(FakeLLM):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.attempts = 0

        def _next_tokens_sync(self, messages: list[dict[str, str]]) -> list[str]:
            self.attempts += 1
            self.first_token_delay_s = 0.25 if self.attempts == 1 else 0.0
            return super()._next_tokens_sync(messages)

    with GpuWorker() as worker:
        llm = StallOnceLLM(
            worker,
            responses=(
                "Stalled opening.",
                "Hi there, please design a URL shortener. What APIs would you start with?",
            ),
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
            clock=FakeClock(),
            watchdogs=WatchdogConfig(opening_llm_ttft_timeout_s=0.05),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        task = ctrl.start_opening_turn()
        assert task is not None
        await task

        assert ctrl.state == SessionState.ACTIVE_LISTENING
        assert llm.attempts == 2
        assert [e for e in ctrl.events if e["type"] == "error"] == []
        assert ctrl.history == [
            {
                "role": "assistant",
                "content": (
                    "Hi there, please design a URL shortener. What APIs would you start with?"
                ),
            }
        ]
        assert controller_mod.OPENING_USER_PROMPT not in "".join(llm.kv_state)
        expected = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert ctrl.kv_belief == expected
        assert "".join(llm.kv_state) == expected


async def test_opening_turn_emits_error_after_second_llm_timeout():
    mode = load_modes()["system_design"]
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=("Slow 1.", "Slow 2."),
            first_token_delay_s=0.25,
            renderer=qwen_like_render,
            simulate_stream_prefill=True,
        )
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            clock=FakeClock(),
            watchdogs=WatchdogConfig(opening_llm_ttft_timeout_s=0.05),
        )
        await ctrl.start()
        task = ctrl.start_opening_turn()
        assert task is not None
        await task

        assert ctrl.state == SessionState.ACTIVE_LISTENING
        assert len(llm.calls) == 2
        errors = [e for e in ctrl.events if e["type"] == "error"]
        assert len(errors) == 1
        assert errors[0]["code"] == "llm_timeout"
        assert errors[0]["recoverable"] is True
        assert ctrl.history == []
        await ctrl.wait_for_background()
        expected = qwen_like_render([{"role": "system", "content": mode.system_prompt}])
        assert ctrl.kv_belief == expected
        assert "".join(llm.kv_state) == expected


async def test_opening_turn_retries_once_after_tts_timeout_and_succeeds():
    mode = load_modes()["system_design"]

    class StallFirstSynthTTS(FakeTTS):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.synth_attempts = 0

        def synthesize(self, text: str, *, cancel_event, voice=None, speed=None):
            self.synth_attempts += 1
            self.chunk_delay_s = 0.25 if self.synth_attempts == 1 else 0.0
            return super().synthesize(text, cancel_event=cancel_event, voice=voice, speed=speed)

    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=("Attempt one.", "Hello, design a rate limiter. Where do we start?"),
            renderer=qwen_like_render,
            simulate_stream_prefill=True,
        )
        tts = StallFirstSynthTTS(worker, chunk_ms=20, chunks_per_word=1)
        ctrl_ref: list[TurnController] = []
        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=FakeClock(),
            watchdogs=WatchdogConfig(opening_tts_chunk_timeout_s=0.05),
            on_audio_down=make_auto_ack(ctrl_ref),
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        task = ctrl.start_opening_turn()
        assert task is not None
        await task

        assert ctrl.state == SessionState.ACTIVE_LISTENING
        assert len(llm.calls) == 2
        assert [e for e in ctrl.events if e["type"] == "error"] == []
        assert ctrl.history == [
            {"role": "assistant", "content": "Hello, design a rate limiter. Where do we start?"}
        ]
        expected = qwen_like_render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert ctrl.kv_belief == expected
        assert "".join(llm.kv_state) == expected

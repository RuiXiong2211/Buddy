import asyncio
import logging
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from voice_agent.config import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.fakes import FakeFinalSTT, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.models.kokoro_tts import KokoroTTS, float32_to_pcm16
from voice_agent.models.nemotron_stt import (
    NemotronStreamingSTT,
    _TokenPiece,
    default_att_context_size,
    group_aligned_tokens,
)
from voice_agent.models.qwen_asr import QwenFinalSTT
from voice_agent.models.qwen_llm import (
    QWEN_GENERATION_PROMPT_OFF,
    QwenLLM,
    render_qwen_messages,
)
from voice_agent.models.silero_vad import VAD_WINDOW_BYTES, SileroVAD
from voice_agent.protocol.codec import AudioFrame
from voice_agent.session import controller as controller_mod
from voice_agent.session.controller import TurnController

pytestmark = pytest.mark.unit


def test_silero_vad_validates_window_size_and_updates_state():
    seen_inputs: list[dict[str, Any]] = []

    class MockSession:
        def run(self, _outputs, feed):
            seen_inputs.append(
                {
                    "input_shape": feed["input"].shape,
                    "state_sum": float(feed["state"].sum()),
                    "sr": int(feed["sr"]),
                }
            )
            next_state = np.ones((2, 1, 128), dtype=np.float32) * len(seen_inputs)
            return [np.array([[0.75]], dtype=np.float32), next_state]

    vad = SileroVAD(session=MockSession())
    with pytest.raises(ValueError, match="512"):
        vad.speech_probability(b"\x00" * 640)

    pcm = np.full(512, 16384, dtype="<i2").tobytes()
    p1 = vad.speech_probability(pcm)
    p2 = vad.speech_probability(pcm)
    assert p1 == pytest.approx(0.75)
    assert p2 == pytest.approx(0.75)
    assert seen_inputs[0]["input_shape"] == (1, 576)
    assert seen_inputs[0]["sr"] == 16000
    assert seen_inputs[0]["state_sum"] == 0.0
    assert seen_inputs[1]["state_sum"] > 0.0

    vad.reset()
    vad.speech_probability(b"\x00" * VAD_WINDOW_BYTES)
    assert seen_inputs[2]["state_sum"] == 0.0


def test_nemotron_group_aligned_tokens_merges_subwords_and_enforces_monotonicity():
    tokens = [
        _TokenPiece("\u2581Kaf", 100, 180),
        _TokenPiece("ka", 180, 260),
        _TokenPiece("\u2581shard", 240, 320),
        _TokenPiece("ing", 320, 400),
    ]
    text, timings = group_aligned_tokens(tokens, base_ms=1000)
    assert text == "Kafka sharding"
    assert [(w.w, w.s_ms, w.e_ms) for w in timings] == [
        ("Kafka", 1100, 1260),
        ("sharding", 1240, 1400),
    ]
    assert timings[0].s_ms <= timings[1].s_ms
    assert timings[0].e_ms <= timings[1].e_ms
    assert default_att_context_size(320) == (56, 3)


async def test_nemotron_streaming_stt_runs_on_worker_with_offset_finalize_and_reset():
    threads_used: list[int] = []
    created_args: list[tuple[int, str, tuple[int, int]]] = []

    class FakeStream:
        def __init__(self) -> None:
            self._calls = 0

        def feed(self, samples: np.ndarray, *, rel_ms: int) -> list[_TokenPiece]:
            del samples, rel_ms
            threads_used.append(threading.get_ident())
            self._calls += 1
            if self._calls == 1:
                return [_TokenPiece("\u2581hel", 80, 160), _TokenPiece("lo", 160, 240)]
            return []

        def finalize(self, *, rel_ms: int) -> list[_TokenPiece]:
            del rel_ms
            threads_used.append(threading.get_ident())
            return [_TokenPiece("\u2581world", 320, 480)]

    def factory(_model, delay_ms: int, language: str, att_ctx: tuple[int, int]):
        created_args.append((delay_ms, language, att_ctx))
        return FakeStream()

    with GpuWorker() as worker:
        stt = NemotronStreamingSTT(worker, model=object(), stream_factory=factory)
        p1 = await stt.feed(b"\x00" * 1024, 5000)
        p2 = await stt.feed(b"\x00" * 1024, 5032)
        final = await stt.finalize()
        await stt.reset()
        after_reset = await stt.finalize()

    assert threads_used and all(tid == worker.thread_id for tid in threads_used)
    assert created_args == [(320, "en-US", (56, 3))]
    assert p1.text == "hello"
    assert p2.text == "hello"
    assert final.text == "hello world"
    assert [(w.w, w.s_ms, w.e_ms) for w in final.word_timings] == [
        ("hello", 5080, 5240),
        ("world", 5320, 5480),
    ]
    assert after_reset.text == ""
    assert after_reset.word_timings == ()


async def test_nemotron_streaming_stt_session_wrapper_path():
    calls: list[dict[str, Any]] = []

    class MockSession:
        def __init__(self) -> None:
            self.done = False
            self._pending: list[str] = []
            self._closed = False

        def feed(self, samples: np.ndarray) -> None:
            if samples.size > 0:
                self._pending.append(" hello")

        def close(self) -> None:
            self._closed = True
            self._pending.append(" world")

        def step(self, *, max_decode_tokens: int = 4) -> list[str]:
            del max_decode_tokens
            if self._pending:
                return [self._pending.pop(0)]
            if self._closed:
                self.done = True
            return []

    class MockModel:
        def create_streaming_session(self, *, transcription_delay_ms: int, language: str):
            calls.append({"delay_ms": transcription_delay_ms, "language": language})
            return MockSession()

    with GpuWorker() as worker:
        stt = NemotronStreamingSTT(worker, model=MockModel())
        p1 = await stt.feed(b"\x00" * 1024, 200)
        final = await stt.finalize()

    assert calls == [{"delay_ms": 320, "language": "en-US"}]
    assert p1.text == "hello"
    assert final.text == "hello world"
    assert final.word_timings[0].s_ms >= 200


async def test_qwen_final_stt_passes_hotwords_normalizes_fillers_and_falls_back(
    caplog: pytest.LogCaptureFixture,
):
    recorded: list[dict[str, Any]] = []
    threads_used: list[int] = []

    class MockQwenASR:
        def __init__(self) -> None:
            self.mode = "ok"

        def generate(self, audio, *, language: str, hotwords: list[str] | None = None):
            threads_used.append(threading.get_ident())
            recorded.append({"samples": len(audio), "language": language, "hotwords": hotwords})
            if self.mode == "raise":
                raise RuntimeError("asr crash")
            if self.mode == "empty":
                return SimpleNamespace(text="   ")
            return SimpleNamespace(text="We use ah Kafka and er Redis.")

    model = MockQwenASR()
    with caplog.at_level(logging.WARNING), GpuWorker() as worker:
        stt = QwenFinalSTT(worker, model=model)
        out = await stt.transcribe(b"\x00" * 640, hotwords=("Kafka", "Redis"))
        assert out == "We use uh Kafka and uh Redis."

        model.mode = "empty"
        fallback_empty = await stt.transcribe(
            b"\x00" * 640, hotwords=("Kafka",), fallback_text="ah fallback text"
        )
        assert fallback_empty == "uh fallback text"

        model.mode = "raise"
        fallback_err = await stt.transcribe(
            b"\x00" * 640, hotwords=("Kafka",), fallback_text="er recovered"
        )
        assert fallback_err == "uh recovered"

    assert all(tid == worker.thread_id for tid in threads_used)
    assert recorded[0] == {"samples": 320, "language": "English", "hotwords": ["Kafka", "Redis"]}
    assert any("empty" in r.message for r in caplog.records)
    assert any("failed" in r.message for r in caplog.records)


class KVCache:
    def __init__(self) -> None:
        self.offset = 0
        self.tokens: list[int] = []

    def append(self, ids: list[int]) -> None:
        self.tokens.extend(ids)
        self.offset = len(self.tokens)

    def trim(self, n: int) -> None:
        if n > 0:
            del self.tokens[-n:]
        self.offset = len(self.tokens)


@dataclass
class MockArraysCache:
    state_list: list[int]

    def append(self, ids: list[int]) -> None:
        self.state_list.extend(ids)


class MockTokenizer:
    eos_token_id = 248046

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._rev: dict[int, str] = {}
        self._next_id = 10

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        for ch in text:
            if ch not in self._vocab:
                self._vocab[ch] = self._next_id
                self._rev[self._next_id] = ch
                self._next_id += 1
            ids.append(self._vocab[ch])
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._rev.get(i, "") for i in ids)


async def test_qwen_llm_prefill_checkpoint_restore_stream_cancel_and_warmup():
    tokenizer = MockTokenizer()
    prefill_chunks: list[int] = []
    step_prompts: list[list[int]] = []
    closed_gens: list[bool] = []
    threads_used: list[int] = []

    def mock_model(batch, *, cache):
        threads_used.append(threading.get_ident())
        ids = list(batch[0])
        prefill_chunks.append(len(ids))
        for layer in cache:
            layer.append(ids)

    def mock_cache_factory(_model):
        return [KVCache(), MockArraysCache([])]

    def mock_step_fn(prompt_ids, _model, *, max_tokens, sampler, prompt_cache, prefill_step_size):
        del sampler, prefill_step_size
        threads_used.append(threading.get_ident())
        ids = list(prompt_ids)
        step_prompts.append(ids)
        for layer in prompt_cache:
            layer.append(ids)
        reply_ids = tokenizer.encode("Hello world!") + [248046]

        def gen():
            try:
                for tok in reply_ids[: max_tokens + 1]:
                    for layer in prompt_cache:
                        layer.append([tok])
                    yield tok, None
            finally:
                closed_gens.append(True)

        return gen()

    with GpuWorker() as worker:
        llm = QwenLLM(
            worker,
            model=mock_model,
            tokenizer=tokenizer,
            prefill_step_size=8,
            cache_factory=mock_cache_factory,
            step_fn=mock_step_fn,
            sampler=object(),
            array_fn=list,
        )
        await llm.warm_up(depth_tokens=20, decode_tokens=4)
        assert llm.kv_text == ""
        assert llm._cache[0].offset == 0

        msgs = [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": "Hi"},
        ]
        rendered = llm.render(msgs)
        assert rendered == render_qwen_messages(msgs)
        await llm.prefill(rendered)
        assert llm.kv_text == rendered
        ckpt = await llm.checkpoint()

        cancel = asyncio.Event()
        collected: list[str] = []
        async for tok in llm.stream(msgs, max_tokens=20, cancel_event=cancel):
            collected.append(tok)
            if len(collected) == 5:
                cancel.set()
        assert "".join(collected) == "Hello"
        assert closed_gens[-1] is True
        assert tokenizer.decode(llm._cache[0].tokens) == (
            rendered + QWEN_GENERATION_PROMPT_OFF + "Hello"
        )
        assert len(step_prompts[-1]) <= 8

        await llm.restore(ckpt)
        assert llm.kv_text == rendered
        assert tokenizer.decode(llm._cache[0].tokens) == rendered
        assert tokenizer.decode(llm._cache[1].state_list) == rendered

        cancel_prefill = asyncio.Event()
        cancel_prefill.set()
        await llm.prefill("should not prefill", cancel_event=cancel_prefill)
        assert llm.kv_text == rendered

        await llm.reset()
        assert llm.kv_text == ""
        assert llm._cache[0].offset == 0

    assert threads_used and all(tid == worker.thread_id for tid in threads_used)
    assert any(size == 8 for size in prefill_chunks)


async def test_qwen_llm_stall_knob_is_cancellable():
    tokenizer = MockTokenizer()
    with GpuWorker() as worker:
        llm = QwenLLM(
            worker,
            model=lambda _b, *, cache: None,
            tokenizer=tokenizer,
            cache_factory=lambda _m: [KVCache()],
            step_fn=lambda *a, **k: iter(()),
            sampler=object(),
            array_fn=list,
            stall_s=5.0,
        )
        cancel = asyncio.Event()

        async def fire_cancel() -> None:
            await asyncio.sleep(0.02)
            cancel.set()

        canceller = asyncio.create_task(fire_cancel())
        tokens = [
            tok
            async for tok in llm.stream(
                [{"role": "user", "content": "hi"}], max_tokens=10, cancel_event=cancel
            )
        ]
        await canceller
        assert tokens == []


async def test_kokoro_tts_converts_pcm_slices_chunks_and_honours_cancel():
    assert (
        float32_to_pcm16(np.array([-2.0, 0.0, 2.0], dtype=np.float32))
        == np.array([-32767, 0, 32767], dtype="<i2").tobytes()
    )

    threads_used: list[int] = []
    closed_gens: list[bool] = []

    class MockKokoro:
        def generate(self, *, text: str, voice: str, speed: float, lang_code: str):
            del text, voice, speed, lang_code
            threads_used.append(threading.get_ident())

            def gen():
                try:
                    for _ in range(3):
                        threads_used.append(threading.get_ident())
                        yield SimpleNamespace(audio=np.zeros(1920, dtype=np.float32))
                finally:
                    closed_gens.append(True)

            return gen()

    with GpuWorker() as worker:
        tts = KokoroTTS(worker, model=MockKokoro(), chunk_ms=40)
        cancel = asyncio.Event()
        chunks: list[bytes] = []
        async for chunk in tts.synthesize("Hello there.", cancel_event=cancel):
            chunks.append(chunk)
            if len(chunks) == 2:
                cancel.set()

    assert len(chunks) == 2
    assert all(len(c) == 1920 for c in chunks)
    assert closed_gens == [True]
    assert threads_used and all(tid == worker.thread_id for tid in threads_used)


async def test_qwen_llm_render_and_kv_for_opening_turn_and_assistant_first_history():
    tokenizer = MockTokenizer()
    mode = load_modes()["system_design"]
    replies = iter(["Design a rate limiter. Begin when ready.", "Tell me about APIs."])
    seen_suffixes: list[str] = []
    cache_resets = 0

    def mock_model(batch, *, cache):
        ids = list(batch[0])
        for layer in cache:
            layer.append(ids)

    def mock_cache_factory(_model):
        nonlocal cache_resets
        cache_resets += 1
        return [KVCache(), MockArraysCache([])]

    def mock_step_fn(prompt_ids, _model, *, max_tokens, sampler, prompt_cache, prefill_step_size):
        del sampler, prefill_step_size
        ids = list(prompt_ids)
        seen_suffixes.append(tokenizer.decode(ids))
        for layer in prompt_cache:
            layer.append(ids)
        reply_ids = tokenizer.encode(next(replies)) + [248046]

        def gen():
            for tok in reply_ids[: max_tokens + 1]:
                for layer in prompt_cache:
                    layer.append([tok])
                yield tok, None

        return gen()

    with GpuWorker() as worker:
        llm = QwenLLM(
            worker,
            model=mock_model,
            tokenizer=tokenizer,
            prefill_step_size=1024,
            cache_factory=mock_cache_factory,
            step_fn=mock_step_fn,
            sampler=object(),
            array_fn=list,
        )
        assistant_first = [
            {"role": "system", "content": "Sys"},
            {"role": "assistant", "content": "Opening."},
        ]
        assert llm.render(assistant_first) == (
            "<|im_start|>system\nSys<|im_end|>\n<|im_start|>assistant\nOpening.<|im_end|>\n"
        )
        opening_prompt = controller_mod.OPENING_USER_PROMPT
        with_ephemeral = [
            {"role": "system", "content": "Sys"},
            {"role": "user", "content": opening_prompt},
        ]
        assert llm.render(with_ephemeral) == (
            f"<|im_start|>system\nSys<|im_end|>\n<|im_start|>user\n{opening_prompt}<|im_end|>\n"
        )

        ctrl_ref: list[TurnController] = []

        def auto_ack(frame: AudioFrame) -> None:
            if frame.end_of_turn:
                ctrl_ref[0].submit_playback_ack(
                    frame.turn_id, frame.ts_ms, last_chunk_idx=frame.seq
                )

        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
            on_audio_down=auto_ack,
        )
        ctrl_ref.append(ctrl)
        await ctrl.start()
        resets_before = cache_resets
        task = ctrl.start_opening_turn()
        assert task is not None
        await task

        expected_open = llm.render(
            [
                {"role": "system", "content": mode.system_prompt},
                {"role": "assistant", "content": "Design a rate limiter. Begin when ready."},
            ]
        )
        assert ctrl.history == [
            {"role": "assistant", "content": "Design a rate limiter. Begin when ready."}
        ]
        assert llm.kv_text == expected_open
        assert ctrl.kv_belief == expected_open
        assert tokenizer.decode(llm._cache[0].tokens) == expected_open
        assert tokenizer.decode(llm._cache[1].state_list) == expected_open
        assert opening_prompt not in expected_open
        assert opening_prompt in seen_suffixes[0]

        await ctrl.run_assistant_turn("I will start with requirements.")
        expected_after_user = llm.render(
            [{"role": "system", "content": mode.system_prompt}, *ctrl.history]
        )
        assert ctrl.history == [
            {"role": "assistant", "content": "Design a rate limiter. Begin when ready."},
            {"role": "user", "content": "I will start with requirements."},
            {"role": "assistant", "content": "Tell me about APIs."},
        ]
        assert llm.kv_text == expected_after_user
        assert ctrl.kv_belief == expected_after_user
        assert tokenizer.decode(llm._cache[0].tokens) == expected_after_user
        assert tokenizer.decode(llm._cache[1].state_list) == expected_after_user
        assert seen_suffixes[1] == QWEN_GENERATION_PROMPT_OFF
        assert cache_resets == resets_before + 1

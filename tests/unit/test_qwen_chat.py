import asyncio
from collections.abc import Iterator, Sequence
from typing import Any

import pytest

from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.devfakes import DevFakeLLM
from voice_agent.models.fakes import FakeLLM
from voice_agent.models.protocols import ChatDelta
from voice_agent.models.qwen_cache import QWEN_THINK_END_TOKEN_ID
from voice_agent.models.qwen_llm import QwenLLM

_STOP_ID = 248046
_THINK_END_ID = QWEN_THINK_END_TOKEN_ID


class _FakeDetokenizer:
    def __init__(self, vocab: dict[int, str]) -> None:
        self._vocab = vocab
        self.last_segment = ""

    def reset(self) -> None:
        self.last_segment = ""

    def add_token(self, token_id: int) -> None:
        self.last_segment = self._vocab.get(token_id, f"<tok:{token_id}>")

    def finalize(self) -> None:
        self.last_segment = ""


class _FakeTokenizer:
    eos_token_id = _STOP_ID

    def __init__(self, vocab: dict[int, str]) -> None:
        self._vocab = vocab
        self.detokenizer = _FakeDetokenizer(vocab)
        self.encoded_texts: list[str] = []

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        if text == "</think>":
            return [_THINK_END_ID]
        self.encoded_texts.append(text)
        return [10 + (idx % 5) for idx in range(max(1, len(text) // 4))]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(self._vocab.get(i, "") for i in ids)


class _FakeCacheLayer:
    def __init__(self) -> None:
        self.offset = 0
        self.tokens: list[int] = []

    def trim(self, n: int) -> None:
        self.offset = max(0, self.offset - n)
        if n > 0:
            self.tokens = self.tokens[:-n]


class _FakeModel:
    def __init__(self) -> None:
        self.prefill_caches: list[list[_FakeCacheLayer]] = []

    def __call__(self, batch: Any, *, cache: list[_FakeCacheLayer]) -> None:
        self.prefill_caches.append(cache)
        for row in batch:
            cache[0].offset += len(row)
            cache[0].tokens.extend(int(x) for x in row)


@pytest.mark.unit
def test_qwen_chat_stream_uses_separate_cache_and_preserves_live_kv() -> None:
    vocab = {
        101: "plan ",
        102: "steps",
        201: "\n\n",
        202: "Final ",
        203: "answer.",
    }
    tokenizer = _FakeTokenizer(vocab)
    model = _FakeModel()
    created_caches: list[list[_FakeCacheLayer]] = []
    step_caches: list[list[_FakeCacheLayer]] = []

    def cache_factory(_model: Any) -> list[Any]:
        c = [_FakeCacheLayer()]
        created_caches.append(c)
        return c

    def step_fn(
        ids: Any,
        _model: Any,
        *,
        max_tokens: int,
        sampler: Any,
        prompt_cache: list[_FakeCacheLayer],
        prefill_step_size: int,
    ) -> Iterator[tuple[int, None]]:
        del ids, max_tokens, sampler, prefill_step_size
        step_caches.append(prompt_cache)
        for tok in (101, 102, _THINK_END_ID, 201, 202, 203, _STOP_ID):
            prompt_cache[0].offset += 1
            yield tok, None

    async def scenario() -> None:
        with GpuWorker() as worker:
            llm = QwenLLM(
                worker,
                model=model,
                tokenizer=tokenizer,
                cache_factory=cache_factory,
                step_fn=step_fn,
                sampler=object(),
                array_fn=lambda ids: list(ids),
            )
            await llm.prefill("live system context")
            live_cache = created_caches[0]
            live_offset_before = live_cache[0].offset
            live_kv_before = llm.kv_text

            deltas: list[ChatDelta] = []
            async for delta in llm.chat_stream(
                [{"role": "system", "content": "coach"}, {"role": "user", "content": "hi"}],
                thinking=True,
                max_thinking_tokens=32,
                max_tokens=32,
                cancel_event=asyncio.Event(),
            ):
                deltas.append(delta)

            assert llm.kv_text == live_kv_before
            assert live_cache[0].offset == live_offset_before
            assert len(created_caches) == 2
            assert step_caches[0] is created_caches[1]
            assert step_caches[0] is not live_cache

            thinking = "".join(d.text for d in deltas if d.kind == "thinking")
            answer = "".join(d.text for d in deltas if d.kind == "answer")
            assert thinking == "plan steps"
            assert answer == "Final answer."
            assert "</think>" not in thinking
            assert "</think>" not in answer

    asyncio.run(scenario())


@pytest.mark.unit
def test_qwen_chat_stream_enforces_thinking_cap_and_continues_to_answer() -> None:
    vocab = {
        101: "t1 ",
        102: "t2 ",
        103: "t3 ",
        104: "t4 ",
        201: "Answer ",
        202: "after ",
        203: "cap.",
    }
    tokenizer = _FakeTokenizer(vocab)
    model = _FakeModel()
    step_calls: list[list[int]] = []

    def step_fn(
        ids: Any,
        _model: Any,
        *,
        max_tokens: int,
        sampler: Any,
        prompt_cache: list[_FakeCacheLayer],
        prefill_step_size: int,
    ) -> Iterator[tuple[int, None]]:
        del max_tokens, sampler, prompt_cache, prefill_step_size
        call_idx = len(step_calls)
        step_calls.append(list(ids))
        seq = (101, 102, 103, 104, 101, 102) if call_idx == 0 else (201, 202, 203, _STOP_ID)
        for tok in seq:
            yield tok, None

    async def scenario() -> None:
        with GpuWorker() as worker:
            llm = QwenLLM(
                worker,
                model=model,
                tokenizer=tokenizer,
                cache_factory=lambda _m: [_FakeCacheLayer()],
                step_fn=step_fn,
                sampler=object(),
                array_fn=lambda ids: list(ids),
            )
            deltas: list[ChatDelta] = []
            async for delta in llm.chat_stream(
                [{"role": "user", "content": "q"}],
                thinking=True,
                max_thinking_tokens=3,
                max_tokens=16,
                cancel_event=asyncio.Event(),
            ):
                deltas.append(delta)

            assert len(step_calls) == 2
            assert any("\n</think>\n\n" in text for text in tokenizer.encoded_texts)
            thinking = "".join(d.text for d in deltas if d.kind == "thinking")
            answer = "".join(d.text for d in deltas if d.kind == "answer")
            assert thinking == "t1 t2 t3 "
            assert answer == "Answer after cap."

    asyncio.run(scenario())


@pytest.mark.unit
def test_qwen_chat_stream_thinking_off_and_cancel_mid_thinking_and_mid_answer() -> None:
    vocab = {
        101: "think1 ",
        102: "think2 ",
        103: "think3 ",
        201: "ans1 ",
        202: "ans2 ",
        203: "ans3 ",
    }
    tokenizer = _FakeTokenizer(vocab)
    model = _FakeModel()

    def step_fn(
        ids: Any,
        _model: Any,
        *,
        max_tokens: int,
        sampler: Any,
        prompt_cache: list[_FakeCacheLayer],
        prefill_step_size: int,
    ) -> Iterator[tuple[int, None]]:
        del ids, max_tokens, sampler, prompt_cache, prefill_step_size
        for tok in (101, 102, 103, _THINK_END_ID, 201, 202, 203, _STOP_ID):
            yield tok, None

    def answer_only_step_fn(
        ids: Any,
        _model: Any,
        *,
        max_tokens: int,
        sampler: Any,
        prompt_cache: list[_FakeCacheLayer],
        prefill_step_size: int,
    ) -> Iterator[tuple[int, None]]:
        del ids, max_tokens, sampler, prompt_cache, prefill_step_size
        for tok in (201, 202, 203, _STOP_ID):
            yield tok, None

    async def scenario() -> None:
        with GpuWorker() as worker:
            llm_off = QwenLLM(
                worker,
                model=model,
                tokenizer=tokenizer,
                cache_factory=lambda _m: [_FakeCacheLayer()],
                step_fn=answer_only_step_fn,
                sampler=object(),
                array_fn=lambda ids: list(ids),
            )
            off_deltas = [
                d
                async for d in llm_off.chat_stream(
                    [{"role": "user", "content": "hi"}],
                    thinking=False,
                    max_tokens=16,
                    cancel_event=asyncio.Event(),
                )
            ]
            assert all(d.kind == "answer" for d in off_deltas)
            assert "".join(d.text for d in off_deltas) == "ans1 ans2 ans3 "
            assert any("<think>\n\n</think>\n\n" in t for t in tokenizer.encoded_texts)

            llm = QwenLLM(
                worker,
                model=model,
                tokenizer=tokenizer,
                cache_factory=lambda _m: [_FakeCacheLayer()],
                step_fn=step_fn,
                sampler=object(),
                array_fn=lambda ids: list(ids),
            )
            cancel_think = asyncio.Event()
            think_deltas: list[ChatDelta] = []
            async for delta in llm.chat_stream(
                [{"role": "user", "content": "hi"}],
                thinking=True,
                max_thinking_tokens=10,
                max_tokens=16,
                cancel_event=cancel_think,
            ):
                think_deltas.append(delta)
                if delta.kind == "thinking":
                    cancel_think.set()
            assert len(think_deltas) == 1
            assert think_deltas[0].kind == "thinking"

            cancel_ans = asyncio.Event()
            ans_deltas: list[ChatDelta] = []
            async for delta in llm.chat_stream(
                [{"role": "user", "content": "hi"}],
                thinking=True,
                max_thinking_tokens=10,
                max_tokens=16,
                cancel_event=cancel_ans,
            ):
                ans_deltas.append(delta)
                if delta.kind == "answer":
                    cancel_ans.set()
            assert any(d.kind == "thinking" for d in ans_deltas)
            assert [d for d in ans_deltas if d.kind == "answer"] == [ChatDelta("answer", "ans1 ")]

    asyncio.run(scenario())


@pytest.mark.unit
def test_fake_and_devfake_chat_stream_preserve_kv_and_quote_prompt() -> None:
    async def scenario() -> None:
        with GpuWorker() as worker:
            fake = FakeLLM(worker)
            await fake.prefill("live kv")
            deltas = [
                d
                async for d in fake.chat_stream(
                    [
                        {"role": "system", "content": "coach"},
                        {"role": "user", "content": "[turn 1, 00:05] Candidate: Redis sharding"},
                    ],
                    thinking=True,
                    max_thinking_tokens=4,
                    max_tokens=50,
                    cancel_event=asyncio.Event(),
                )
            ]
            assert fake.kv_state == ["live kv"]
            assert any(d.kind == "thinking" for d in deltas)
            ans = "".join(d.text for d in deltas if d.kind == "answer")
            assert "Redis sharding" in ans

            dev = DevFakeLLM(worker)
            await dev.prefill("dev kv")
            dev_deltas = [
                d
                async for d in dev.chat_stream(
                    [
                        {"role": "system", "content": "coach"},
                        {"role": "user", "content": "[turn 1, 00:05] Candidate: Kafka partition"},
                    ],
                    thinking=True,
                    max_thinking_tokens=20,
                    max_tokens=50,
                    cancel_event=asyncio.Event(),
                )
            ]
            assert dev._kv_state == ["dev kv"]
            assert any(d.kind == "thinking" for d in dev_deltas)
            assert "Kafka partition" in "".join(d.text for d in dev_deltas if d.kind == "answer")

    asyncio.run(scenario())

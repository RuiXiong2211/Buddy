import io
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from voice_agent.gpu_worker import GpuWorker
from voice_agent.models import qwen_cache
from voice_agent.models.qwen_cache import QWEN_STOP_IDS, resolve_stop_ids
from voice_agent.models.qwen_vlm import QwenVlmAnalyzer


def _png_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 24), (240, 240, 240)).save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.unit
def test_resolve_stop_ids_handles_list_set_int_and_none() -> None:
    assert resolve_stop_ids(SimpleNamespace(eos_token_ids=[1, 2], eos_token_id=3)) == (
        set(QWEN_STOP_IDS) | {1, 2, 3}
    )
    assert resolve_stop_ids(SimpleNamespace(eos_token_ids={4, 5}, eos_token_id=None)) == (
        set(QWEN_STOP_IDS) | {4, 5}
    )
    assert resolve_stop_ids(SimpleNamespace(eos_token_ids=None, eos_token_id=None)) == set(
        QWEN_STOP_IDS
    )
    assert resolve_stop_ids(SimpleNamespace(eos_token_ids=9, eos_token_id=[10, 11])) == (
        set(QWEN_STOP_IDS) | {9, 10, 11}
    )


@pytest.mark.unit
def test_resolve_stop_ids_survives_int_qwen_stop_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(qwen_cache, "QWEN_STOP_IDS", 248046)
    tok = SimpleNamespace(eos_token_ids=None, eos_token_id=151645)
    assert resolve_stop_ids(tok) == frozenset({248046, 151645})


@pytest.mark.unit
def test_vlm_analyse_sync_resolves_processor_tokenizer_stop_ids() -> None:
    class FakeProcessorTokenizer:
        eos_token_id = 151645
        eos_token_ids = [151643, 151645]

        def decode(self, tokens: list[int]) -> str:
            vocab = {10: "Gateway", 11: " -> ", 12: "DB"}
            return "".join(vocab.get(t, "") for t in tokens)

    processor = SimpleNamespace(tokenizer=FakeProcessorTokenizer())
    model = SimpleNamespace(language_model=SimpleNamespace())

    def fake_prepare_inputs(_model: Any, _proc: Any, _img: Any, _prompt: str) -> dict[str, Any]:
        return {
            "input_ids": [1, 2, 3],
            "pixel_values": None,
            "attention_mask": [1, 1, 1],
            "image_grid_thw": None,
        }

    def fake_generate_step(*_args: Any, **_kwargs: Any) -> Any:
        yield 10, None
        yield 11, None
        yield 12, None
        yield 151645, None
        yield 99, None

    with GpuWorker() as worker:
        analyzer = QwenVlmAnalyzer(
            worker,
            model=model,
            processor=processor,
            owns_worker=False,
            prepare_inputs_fn=fake_prepare_inputs,
            make_cache_fn=lambda _m: [],
            generate_step_fn=fake_generate_step,
            sampler_fn=lambda: None,
            rope_kwargs_fn=lambda _lm, _ids, _grid, _mask: {},
        )
        result = analyzer._analyse_sync(_png_bytes(), "Check architecture", 32)
        assert result == "Gateway -> DB"

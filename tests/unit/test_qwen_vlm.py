import io
from typing import Any

import pytest
from PIL import Image

from voice_agent.analysis.prompt import ANALYSIS_SYSTEM_PROMPT, build_analysis_context
from voice_agent.config.analysis import DIAGRAM_IMAGE_HARD_CEILING, DIAGRAM_IMAGE_MAX_LONG_SIDE
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.qwen_vlm import (
    IMAGE_PAD,
    QwenVlmAnalyzer,
    build_vlm_prompt,
    decode_diagram_rgb,
    downscale_diagram_png,
)


def _make_png(width: int, height: int, *, mode: str = "RGB") -> bytes:
    color: Any = (255, 255, 255, 255) if mode == "RGBA" else (240, 240, 240)
    img = Image.new(mode, (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_downscale_diagram_png_caps_long_side_and_never_enlarges():
    large = _make_png(2048, 1024)
    scaled = downscale_diagram_png(large, max_long_side=DIAGRAM_IMAGE_MAX_LONG_SIDE)
    with Image.open(io.BytesIO(scaled)) as out:
        assert out.size == (1024, 512)
        assert max(out.size) <= DIAGRAM_IMAGE_MAX_LONG_SIDE

    small = _make_png(400, 300)
    unchanged = downscale_diagram_png(small, max_long_side=DIAGRAM_IMAGE_MAX_LONG_SIDE)
    assert unchanged == small
    with Image.open(io.BytesIO(unchanged)) as out_small:
        assert out_small.size == (400, 300)

    tall = _make_png(1200, 2400, mode="RGBA")
    hard_capped = downscale_diagram_png(tall, max_long_side=4000)
    with Image.open(io.BytesIO(hard_capped)) as out_tall:
        assert max(out_tall.size) == DIAGRAM_IMAGE_HARD_CEILING
        assert out_tall.mode == "RGB"


def test_downscale_diagram_png_rejects_empty_and_invalid_bytes():
    with pytest.raises(ValueError, match="empty_image"):
        downscale_diagram_png(b"")
    with pytest.raises(ValueError, match="invalid_image"):
        downscale_diagram_png(b"not a png at all")


def test_build_analysis_context_reuses_chat_formatting_and_trims():
    session = {
        "title": "Design a URL shortener",
        "topic": "Design a URL shortener",
        "notes": "## High level design\n- Redis cache in front of Postgres",
        "transcript": [
            {
                "speaker": "agent",
                "text": "Walk me through the architecture.",
                "status": "final",
                "at_ms": 1000,
            },
            {
                "speaker": "user",
                "text": "We use a load balancer and Redis.",
                "status": "final",
                "at_ms": 65000,
            },
        ],
    }
    ctx = build_analysis_context(session)
    assert "Topic: Design a URL shortener" in ctx
    assert "Redis cache in front of Postgres" in ctx
    assert "[turn 1, 00:01] Interviewer: Walk me through the architecture." in ctx
    assert "[turn 2, 01:05] Candidate: We use a load balancer and Redis." in ctx

    empty_notes_ctx = build_analysis_context({**session, "notes": ""})
    assert "No notes were written during this session." in empty_notes_ctx

    long_transcript = [
        {
            "speaker": "user",
            "text": f"Turn {i} " + ("scaling " * 40),
            "status": "final",
            "at_ms": i * 1000,
        }
        for i in range(40)
    ]
    trimmed = build_analysis_context({**session, "transcript": long_transcript}, token_budget=600)
    assert "turns omitted]" in trimmed
    assert "[turn 1, 00:00]" in trimmed
    assert "[turn 40, 00:39]" in trimmed


def test_build_vlm_prompt_has_thinking_off_and_image_pad():
    prompt = build_vlm_prompt("Topic: Rate limiter")
    assert ANALYSIS_SYSTEM_PROMPT in prompt
    assert f"<|im_start|>user\n{IMAGE_PAD}Topic: Rate limiter<|im_end|>\n" in prompt
    assert prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n")


async def test_qwen_vlm_analyzer_with_injected_mocks():
    seen: dict[str, Any] = {}

    class _FakeTokenizer:
        eos_token_id = 248046

        def decode(self, tokens: list[int]) -> str:
            return " ".join(f"tok{t}" for t in tokens)

    class _FakeProcessor:
        tokenizer = _FakeTokenizer()

    class _FakeConfig:
        image_token_index = 999

    class _FakeLM:
        _position_ids: Any = "dirty"
        _rope_deltas: Any = "dirty"

    class _FakeModel:
        config = _FakeConfig()
        language_model = _FakeLM()

    def fake_prepare(model: Any, processor: Any, image: Image.Image, prompt: str) -> dict[str, Any]:
        seen["image_size"] = image.size
        seen["prompt"] = prompt
        return {
            "input_ids": [[1, 2, 3]],
            "pixel_values": "px",
            "attention_mask": "mask",
            "image_grid_thw": "grid",
        }

    def fake_make_cache(model: Any) -> list[str]:
        seen["cache_reset"] = (
            model.language_model._position_ids,
            model.language_model._rope_deltas,
        )
        return ["cache"]

    def fake_rope(lm: Any, ids: Any, grid: Any, mask: Any) -> dict[str, Any]:
        del lm, ids, mask
        return {"position_ids": "pos", "rope_deltas": "delta", "image_grid_thw": grid}

    def fake_generate_step(
        ids: Any,
        model: Any,
        pixel_values: Any,
        mask: Any,
        *,
        max_tokens: int,
        sampler: Any,
        prompt_cache: Any,
        prefill_step_size: int,
        **extra: Any,
    ):
        del ids, model, pixel_values, mask, prompt_cache, prefill_step_size, extra
        seen["max_tokens"] = max_tokens
        seen["sampler"] = sampler
        try:
            yield 10, None
            yield 20, None
            yield 248046, None
            yield 30, None
        finally:
            seen["gen_closed"] = True

    with GpuWorker(name="test-vlm") as worker:
        analyzer = QwenVlmAnalyzer(
            worker,
            model=_FakeModel(),
            processor=_FakeProcessor(),
            owns_worker=False,
            prepare_inputs_fn=fake_prepare,
            make_cache_fn=fake_make_cache,
            generate_step_fn=fake_generate_step,
            sampler_fn=lambda: "greedy-temp-0",
            rope_kwargs_fn=fake_rope,
        )
        large_png = _make_png(2048, 1024)
        text = await analyzer.analyse(large_png, "Topic: Cache", max_tokens=50)
        assert text == "tok10 tok20"
        assert seen["image_size"] == (1024, 512)
        assert seen["max_tokens"] == 50
        assert seen["sampler"] == "greedy-temp-0"
        assert seen["gen_closed"] is True
        assert "<think>\n\n</think>\n\n" in seen["prompt"]
        analyzer.close()
        with pytest.raises(RuntimeError, match="closed"):
            await analyzer.analyse(large_png, "Topic: Cache")


def test_decode_diagram_rgb_converts_rgba_to_rgb():
    rgba = _make_png(300, 200, mode="RGBA")
    img = decode_diagram_rgb(rgba)
    assert img.mode == "RGB"
    assert img.size == (300, 200)

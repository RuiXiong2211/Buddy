import io

import pytest
from PIL import Image, ImageDraw

from bench.llm_common import GB, mx_memory
from voice_agent.models.qwen_vlm import QwenVlmAnalyzer

pytestmark = pytest.mark.hardware


def _fixture_diagram_png() -> bytes:
    img = Image.new("RGB", (800, 400), "white")
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 140, 240, 260), outline="black", width=4)
    draw.text((100, 190), "Client", fill="black")
    draw.rectangle((320, 140, 520, 260), outline="black", width=4)
    draw.text((360, 190), "API Server", fill="black")
    draw.rectangle((600, 140, 760, 260), outline="black", width=4)
    draw.text((640, 190), "Redis", fill="black")
    draw.line((240, 200, 320, 200), fill="black", width=4)
    draw.line((520, 200, 600, 200), fill="black", width=4)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


async def test_qwen_vlm_analyzer_real_smoke():
    import mlx.core as mx

    mx.clear_cache()
    baseline_gb = mx_memory()["mx_active_gb"]
    analyzer = await QwenVlmAnalyzer.create()
    try:
        context = (
            "Topic: Design a cache layer\n\n"
            "## Candidate's notes (written during the session)\n\n"
            "Client calls API Server backed by Redis.\n\n"
            "## Transcript\n\n"
            "[turn 1, 00:05] Candidate: Client sends requests to API Server and Redis."
        )
        text = await analyzer.analyse(_fixture_diagram_png(), context, max_tokens=120)
    finally:
        analyzer.close()
    after_gb = mx.get_active_memory() / GB
    assert text.strip()
    assert "<think>" not in text
    assert after_gb <= baseline_gb + 1.5

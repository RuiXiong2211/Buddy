import asyncio
from typing import Any

import pytest

from voice_agent.app_main import build_real_models
from voice_agent.models.residency import ModelResidency

pytestmark = pytest.mark.hardware

_GB = float(1024**3)


async def test_real_model_residency_unload_releases_memory_and_reloads():
    import mlx.core as mx

    current: list[Any] = [None]
    res = ModelResidency(
        models_factory=lambda: build_real_models(warm_up_tokens=16000),
        set_models=lambda b: current.__setitem__(0, b),
        set_ready=lambda _ok, _r: None,
        min_load_available_gb=0.0,
    )
    try:
        assert await res.load_now(force=True, check_memory=False) is True
        loaded_gb = mx.get_active_memory() / _GB
        assert loaded_gb > 15.0

        await res.unload()
        unloaded_gb = mx.get_active_memory() / _GB
        assert loaded_gb - unloaded_gb > 15.0

        assert await res.load_now(force=True, check_memory=False) is True
        bundle = current[0]
        assert bundle is not None
        tokens: list[str] = []
        async for delta in bundle.llm.stream(
            [
                {"role": "system", "content": "Answer in one word."},
                {"role": "user", "content": "Say hello."},
            ],
            max_tokens=4,
            cancel_event=asyncio.Event(),
        ):
            tokens.append(delta)
            break
        assert "".join(tokens).strip()
    finally:
        await res.shutdown()

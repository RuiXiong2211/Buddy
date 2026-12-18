import asyncio

import pytest

from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.qwen_llm import QwenLLM
from voice_agent.scoring.runner import run_scorecard_job


@pytest.mark.hardware
async def test_real_qwen_scorecard_json_validity() -> None:
    session = {
        "mode": "system_design",
        "topic": "Design a distributed rate limiter",
        "active_duration_ms": 600_000,
        "notes": "API: POST /v1/allow\nNon-functional: 100k QPS, p99 < 10ms",
        "diagram_analysis": {"status": "done", "text": "API Gateway -> Redis Cluster -> Postgres."},
        "transcript": [
            {
                "speaker": "agent",
                "text": "Design a distributed rate limiter for high-traffic APIs.",
                "at_ms": 1000,
            },
            {
                "speaker": "user",
                "text": (
                    "We need an allow endpoint taking tenant id and key, supporting 100k QPS "
                    "at under 10 milliseconds p99 latency. I will use a token bucket stored in "
                    "Redis with Lua scripts for atomicity, sharded by tenant id across a Redis "
                    "cluster, and fail open if Redis is temporarily unreachable."
                ),
                "at_ms": 20000,
            },
        ],
    }
    with GpuWorker() as worker:
        llm = await QwenLLM.create(worker)
        result = await run_scorecard_job(llm, session, cancel_event=asyncio.Event())
        assert result["status"] == "done"
        assert len(result["axes"]) == 6
        assert len(result["drills"]) == 3
        assert result["overall"]["bar"] in ("below", "borderline", "meets", "exceeds")

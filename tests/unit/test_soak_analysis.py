import asyncio
import json
import os
import threading

import psutil
import pytest

from voice_agent.app_main import build_fake_models, create_server_app
from voice_agent.ops.sampler import (
    INTERVAL_ENV,
    STATS_ENV,
    StatsSampler,
    sampler_from_env,
    take_sample,
)
from voice_agent.ops.soak_analysis import evaluate, percentile, unexpected_errors, window_growth

pytestmark = pytest.mark.unit


def series(values, *, key="rss_mb", step=10.0, start=1000.0):
    return [{"t": start + i * step, key: v} for i, v in enumerate(values)]


def test_percentile_is_nearest_rank():
    values = list(range(1, 101))
    assert percentile(values, 95) == 95
    assert percentile(values, 100) == 100
    assert percentile([5.0], 95) == 5.0
    assert percentile([], 95) is None
    assert percentile([3, 1, 2], 50) == 2


def test_growth_compares_first_and_last_window_means():
    samples = series([100.0] * 60 + [100.0 + i for i in range(1, 61)])
    growth = window_growth(samples, "rss_mb", window_s=100.0)
    assert growth is not None
    assert growth.first_mean == 100.0
    assert growth.last_mean > 150.0
    assert growth.growth == pytest.approx(growth.last_mean - 100.0)


def test_flat_series_has_no_growth_and_passes():
    samples = series([500.0] * 120)
    growth = window_growth(samples, "rss_mb", window_s=300.0)
    assert growth is not None
    assert growth.growth == 0.0


def test_too_short_a_series_is_an_error():
    with pytest.raises(ValueError, match="need at least"):
        window_growth(series([1.0] * 10), "rss_mb", window_s=600.0)


def test_missing_key_means_no_growth_result():
    assert window_growth(series([1.0] * 100, key="other"), "rss_mb", window_s=100.0) is None
    assert window_growth([], "rss_mb", window_s=100.0) is None


def test_evaluate_flags_memory_growth():
    samples = [{**s, "mlx_active_mb": None} for s in series([100.0] * 60 + [900.0] * 60)]
    failures = evaluate(
        samples=samples,
        latencies_ms=[100.0] * 20,
        error_codes=[],
        window_s=200.0,
        max_growth_mb=512.0,
        max_p95_ms=1000.0,
    )
    assert len(failures) == 1
    assert "rss_mb grew" in failures[0]


def test_evaluate_checks_mlx_memory_when_present():
    samples = [
        {"t": 1000.0 + i * 10.0, "rss_mb": 100.0, "mlx_active_mb": 10.0 if i < 60 else 2000.0}
        for i in range(120)
    ]
    failures = evaluate(
        samples=samples,
        latencies_ms=[1.0],
        error_codes=[],
        window_s=200.0,
        max_growth_mb=512.0,
        max_p95_ms=1000.0,
    )
    assert any("mlx_active_mb grew" in f for f in failures)


def test_evaluate_flags_p95_latency():
    latencies = [100.0] * 90 + [5000.0] * 10
    failures = evaluate(
        samples=series([1.0] * 100),
        latencies_ms=latencies,
        error_codes=[],
        window_s=100.0,
        max_growth_mb=512.0,
        max_p95_ms=1000.0,
    )
    assert any("p95" in f for f in failures)


def test_evaluate_passes_a_clean_run():
    failures = evaluate(
        samples=series([300.0 + (i % 3) for i in range(120)]),
        latencies_ms=[400.0] * 50,
        error_codes=["low_power_mode"],
        window_s=200.0,
        max_growth_mb=512.0,
        max_p95_ms=1000.0,
    )
    assert failures == []


def test_evaluate_flags_unexpected_error_codes_and_missing_latencies():
    failures = evaluate(
        samples=series([1.0] * 100),
        latencies_ms=[],
        error_codes=["stt_error", "client_exception:TimeoutError", "low_power_mode"],
        window_s=100.0,
        max_growth_mb=512.0,
        max_p95_ms=1000.0,
    )
    assert any("stt_error" in f and "TimeoutError" in f for f in failures)
    assert any("no turn latencies" in f for f in failures)


def test_unexpected_errors_respects_the_expected_set():
    assert unexpected_errors(["a", "b", "a"], frozenset({"b"})) == ["a"]


def test_take_sample_reads_process_stats_and_mlx():
    sample = take_sample(
        psutil.Process(os.getpid()), 3.14159, now=5.0, mlx_fn=lambda: (12.34, 56.78)
    )
    assert sample["t"] == 5.0
    assert sample["rss_mb"] > 0
    assert sample["fds"] > 0
    assert sample["mlx_active_mb"] == 12.3
    assert sample["mlx_peak_mb"] == 56.8
    assert sample["loop_lag_ms"] == 3.1
    assert "swap_used_mb" in sample


def test_sampler_from_env(monkeypatch, tmp_path):
    monkeypatch.delenv(STATS_ENV, raising=False)
    assert sampler_from_env() is None
    monkeypatch.setenv(STATS_ENV, str(tmp_path / "s.jsonl"))
    monkeypatch.setenv(INTERVAL_ENV, "0.5")
    sampler = sampler_from_env()
    assert sampler is not None
    assert sampler._interval_s == 0.5


async def test_sampler_writes_jsonl_lines(tmp_path):
    path = tmp_path / "nested" / "stats.jsonl"
    sampler = StatsSampler(path, 0.05)
    sampler.start()
    await asyncio.sleep(0.4)
    await sampler.stop()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) >= 3
    assert {"t", "rss_mb", "mlx_active_mb", "swap_used_mb", "fds", "loop_lag_ms"} <= set(rows[0])


async def test_sampler_measures_event_loop_lag(tmp_path):
    path = tmp_path / "stats.jsonl"
    sampler = StatsSampler(path, 0.3)
    sampler.start()
    await asyncio.sleep(0.15)
    threading.Event().wait(0.25)
    await asyncio.sleep(0.4)
    await sampler.stop()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert max(r["loop_lag_ms"] for r in rows) > 100.0


async def test_server_lifespan_runs_the_sampler_when_enabled(monkeypatch, tmp_path):
    path = tmp_path / "stats.jsonl"
    monkeypatch.setenv(STATS_ENV, str(path))
    monkeypatch.setenv(INTERVAL_ENV, "0.05")
    app = create_server_app(
        models_factory=lambda: build_fake_models(warm_up_tokens=0),
        data_dir=tmp_path / "data",
        latency_log_path=tmp_path / "turns.jsonl",
        low_power_checker=lambda: False,
        web_dist_dir=None,
    )
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0.3)
    assert path.read_text().strip()

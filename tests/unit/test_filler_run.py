import pytest

from bench.filler_run import chunk_bounds, latency_stats, parse_args, preflight, read_clip

pytestmark = pytest.mark.unit


def test_chunk_bounds_cover_all_samples_with_short_tail():
    assert chunk_bounds(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert chunk_bounds(0, 4) == []


def test_latency_stats_percentiles():
    stats = latency_stats([10.0, 20.0, 30.0, 40.0, 100.0])
    assert stats["count"] == 5
    assert stats["p50_ms"] == 30.0
    assert stats["max_ms"] == 100.0
    assert 40.0 < stats["p95_ms"] <= 100.0


def test_latency_stats_empty():
    assert latency_stats([]) == {"count": 0}


def test_preflight_reports_missing_clip(tmp_path):
    message = preflight(tmp_path / "nope.wav", "x")
    assert message is not None and "Missing clip" in message


def test_preflight_reports_missing_model(tmp_path, monkeypatch):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"")
    monkeypatch.setattr("bench.filler_run.shutil.which", lambda name: "/usr/bin/ffmpeg")
    message = preflight(clip, "mlx-community/not-a-real-model-xyz")
    assert message is not None and "Model not downloaded" in message


def test_preflight_accepts_local_model_dir(tmp_path, monkeypatch):
    clip = tmp_path / "clip.wav"
    clip.write_bytes(b"")
    monkeypatch.setattr("bench.filler_run.shutil.which", lambda name: "/usr/bin/ffmpeg")
    assert preflight(clip, str(tmp_path)) is None


def test_read_clip_downmixes_and_resamples(tmp_path):
    import wave

    import numpy as np

    path = tmp_path / "c.wav"
    stereo = np.zeros((48000, 2), dtype=np.int16)
    stereo[:, 0] = 16384
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(48000)
        wav.writeframes(stereo.tobytes())
    audio = read_clip(path)
    assert abs(len(audio) - 16000) <= 2
    assert abs(float(audio[8000]) - 0.25) < 0.01


def test_parse_args_defaults_model_per_engine():
    assert parse_args([]).model == "mlx-community/parakeet-tdt-0.6b-v2"
    assert "nemotron" in parse_args(["--engine", "nemotron"]).model
    assert parse_args(["--engine", "nemotron", "--model", "x"]).model == "x"

import json
import wave
from pathlib import Path

import numpy as np
import pytest

from bench.p1_harness import (
    FRAME_BYTES,
    HarnessConfig,
    load_wav_16k_pcm,
    run_in_process_fakes,
)
from voice_agent.session.playback import WatchdogConfig

pytestmark = pytest.mark.unit


def write_test_wav(path: Path, *, sample_rate: int = 16000, duration_s: float = 0.32) -> Path:
    samples = np.full(int(sample_rate * duration_s), 1200, dtype="<i2")
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(samples.tobytes())
    return path


def test_load_wav_16k_pcm_resamples_24k_and_truncates(tmp_path):
    wav_24k = write_test_wav(tmp_path / "tone24k.wav", sample_rate=24000, duration_s=1.0)
    pcm = load_wav_16k_pcm(wav_24k, max_seconds=0.5)
    assert len(pcm) % 2 == 0
    expected = int(16000 * 0.5) * 2
    assert abs(len(pcm) - expected) <= 64


async def test_p1_harness_in_process_fakes_full_turn_and_pause_resume(tmp_path):
    wav = write_test_wav(tmp_path / "speech.wav", duration_s=0.20)
    pcm = load_wav_16k_pcm(wav)
    client_jsonl = tmp_path / "client.jsonl"
    server_jsonl = tmp_path / "server.jsonl"
    cfg = HarnessConfig(
        mode="system_design",
        topic="URL shortener",
        pace=0.0,
        trailing_silence_ms=800,
        inject_pause_resume=True,
        output_jsonl=client_jsonl,
    )
    result = await run_in_process_fakes(
        pcm,
        cfg,
        latency_log_path=server_jsonl,
        vad_probs=[0.9] * 6 + [0.1] * 26,
    )
    assert result.session_id
    assert result.audio_down_frames > 0
    assert result.turns_acked >= 1
    states = [e["state"] for e in result.events if e.get("type") == "session.state"]
    assert "paused" in states
    assert "active_thinking" in states
    assert "active_speaking" in states
    assert states[-1] == "ended"
    finals = [e for e in result.events if e.get("type") == "transcript.final"]
    assert [f["speaker"] for f in finals] == ["agent", "user", "agent"]
    server_rows = [json.loads(line) for line in server_jsonl.read_text().splitlines()]
    assert len(server_rows) == 2
    assert server_rows[0]["opening"] is True
    assert server_rows[0]["end_of_speech_to_first_audio_ms"] is None
    assert server_rows[1]["opening"] is False
    assert server_rows[1]["end_of_speech_to_first_audio_ms"] is not None
    client_rows = [json.loads(line) for line in client_jsonl.read_text().splitlines()]
    assert len(client_rows) == 2


async def test_p1_harness_in_process_barge_in(tmp_path):
    pcm = b"\x20\x00" * (FRAME_BYTES // 2 * 8)
    cfg = HarnessConfig(
        mode="system_design",
        headphones=True,
        pace=0.0,
        trailing_silence_ms=800,
        inject_barge_in=True,
        turn_wait_timeout_s=5.0,
    )
    vad_probs = [0.9] * 5 + [0.1] * 25 + [0.9] * 5 + [0.1] * 25
    result = await run_in_process_fakes(
        pcm,
        cfg,
        latency_log_path=tmp_path / "barge.jsonl",
        vad_probs=vad_probs,
    )
    assert result.tts_stops >= 1
    assert result.turns_acked >= 2
    assert any(
        e.get("type") == "transcript.final"
        and e.get("speaker") == "agent"
        and e.get("status") == "interrupted"
        for e in result.events
    )


async def test_p1_harness_in_process_llm_stall_recovers(tmp_path):
    pcm = b"\x20\x00" * (FRAME_BYTES // 2 * 10)
    cfg = HarnessConfig(
        mode="system_design",
        pace=0.0,
        trailing_silence_ms=800,
        expect_llm_stall=True,
        turn_wait_timeout_s=5.0,
    )
    result = await run_in_process_fakes(
        pcm,
        cfg,
        latency_log_path=tmp_path / "stall.jsonl",
        stall_llm_s=0.5,
        watchdogs=WatchdogConfig(llm_ttft_timeout_s=0.08, llm_token_timeout_s=0.08),
        vad_probs=[0.9] * 6 + [0.1] * 26,
    )
    assert any(
        e.get("type") == "error" and e.get("code") == "llm_timeout" and e.get("recoverable")
        for e in result.events
    )
    states = [e["state"] for e in result.events if e.get("type") == "session.state"]
    assert states[-2] == "active_listening"
    assert states[-1] == "ended"

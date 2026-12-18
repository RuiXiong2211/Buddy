import asyncio
import math
import subprocess
import sys

import numpy as np
import pytest
from starlette.testclient import TestClient

from voice_agent.app_main import (
    FAKE_MODELS_ENV,
    build_fake_models,
    create_server_app,
    parse_args,
)
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.devfakes import (
    DEFAULT_FINAL_SENTENCE,
    DEFAULT_LLM_REPLIES,
    TTS_CHUNK_BYTES,
    VAD_WINDOW_BYTES,
    VAD_WINDOW_SAMPLES,
    DevFakeFinalSTT,
    DevFakeLLM,
    DevFakeStreamingSTT,
    DevFakeTTS,
    EnergyVAD,
)

pytestmark = pytest.mark.unit


def _sine_window_16k(freq_hz: float = 440.0, amplitude: float = 6000.0) -> bytes:
    t = np.arange(VAD_WINDOW_SAMPLES, dtype=np.float64) / 16000.0
    samples = np.rint(np.sin(2.0 * math.pi * freq_hz * t) * amplitude).astype("<i2")
    return samples.tobytes()


def test_energy_vad_detects_speech_with_hangover_and_rejects_bad_size():
    vad = EnergyVAD(rms_threshold=0.015, hangover_windows=2)
    silence = b"\x00" * VAD_WINDOW_BYTES
    voiced = _sine_window_16k()

    assert vad.speech_probability(silence) < 0.5
    assert vad.speech_probability(voiced) >= 0.5
    assert vad.speech_probability(silence) >= 0.5
    assert vad.speech_probability(silence) >= 0.5
    assert vad.speech_probability(silence) < 0.5

    vad.speech_probability(voiced)
    vad.reset()
    assert vad.speech_probability(silence) < 0.5

    with pytest.raises(ValueError):
        vad.speech_probability(b"\x00" * 640)


async def test_dev_streaming_and_final_stt_and_cycling_llm():
    with GpuWorker() as worker:
        sstt = DevFakeStreamingSTT(worker)
        chunk = _sine_window_16k()
        first = await sstt.feed(chunk, 0)
        assert first.text.startswith("(speech ")
        for step in range(1, 20):
            last = await sstt.feed(chunk, step * 32)
        assert "(speech 0.6 s)" in last.text
        finalized = await sstt.finalize()
        assert finalized.text == last.text
        await sstt.reset()
        after_reset = await sstt.finalize()
        assert after_reset.text == "(speech 0.0 s)"

        fstt = DevFakeFinalSTT(worker)
        assert await fstt.transcribe(chunk) == DEFAULT_FINAL_SENTENCE

        llm = DevFakeLLM(worker)
        await llm.warm_up(depth_tokens=16000)
        outputs: list[str] = []
        for _ in range(len(DEFAULT_LLM_REPLIES) + 1):
            cancel = asyncio.Event()
            parts = [
                tok
                async for tok in llm.stream(
                    [{"role": "user", "content": "hi"}],
                    max_tokens=120,
                    cancel_event=cancel,
                )
            ]
            outputs.append("".join(parts))
        assert outputs[0] == DEFAULT_LLM_REPLIES[0]
        assert outputs[1] == DEFAULT_LLM_REPLIES[1]
        assert outputs[-1] == DEFAULT_LLM_REPLIES[0]
        assert outputs[0].endswith("?")
        assert "design" in outputs[0].lower()


async def test_dev_tts_produces_soft_24k_tone_chunks_and_honors_cancel():
    with GpuWorker() as worker:
        tts = DevFakeTTS(worker)
        cancel = asyncio.Event()
        chunks = [
            chunk
            async for chunk in tts.synthesize(
                "Good start on the architecture.", cancel_event=cancel
            )
        ]
        assert len(chunks) >= 10
        assert all(len(c) == TTS_CHUNK_BYTES for c in chunks)
        pcm = np.frombuffer(b"".join(chunks), dtype="<i2")
        peak = int(np.max(np.abs(pcm)))
        assert 500 <= peak <= 4000

        cancel2 = asyncio.Event()
        short: list[bytes] = []
        async for chunk in tts.synthesize(
            "Walk me through your capacity estimate.", cancel_event=cancel2
        ):
            short.append(chunk)
            cancel2.set()
        assert len(short) == 1


def test_real_startup_module_import_does_not_import_devfakes():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, voice_agent.app_main; "
            "assert 'voice_agent.models.devfakes' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


async def test_fake_models_env_and_cli_build_ready_server(monkeypatch, tmp_path):
    assert parse_args(["--fake-models"]).fake_models is True
    assert parse_args([]).fake_models is False

    bundle = await build_fake_models(warm_up_tokens=16000)
    try:
        assert isinstance(bundle.vad, EnergyVAD)
        assert isinstance(bundle.streaming_stt, DevFakeStreamingSTT)
        assert isinstance(bundle.final_stt, DevFakeFinalSTT)
        assert isinstance(bundle.llm, DevFakeLLM)
        assert isinstance(bundle.tts, DevFakeTTS)
    finally:
        bundle.close()

    monkeypatch.setenv(FAKE_MODELS_ENV, "1")
    app = create_server_app(
        latency_log_path=tmp_path / "turns.jsonl",
        low_power_checker=lambda: False,
        data_dir=tmp_path / "data",
    )
    with TestClient(app, base_url="http://127.0.0.1:8765") as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ready", "ready": True, "models": "loaded"}
        assert isinstance(app.state.models.vad, EnergyVAD)

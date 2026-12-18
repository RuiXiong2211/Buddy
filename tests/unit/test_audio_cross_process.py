import asyncio
import math
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import pytest

from bench.p1_harness import HarnessConfig, run_live_ws
from voice_agent.storage import DATA_DIR_ENV

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[2]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _tone_pcm(voiced_ms: int) -> bytes:
    t = np.arange(16 * voiced_ms, dtype=np.float64) / 16000.0
    return np.rint(np.sin(2.0 * math.pi * 440.0 * t) * 8000.0).astype("<i2").tobytes()


def _wait_ready(port: int, proc: subprocess.Popen[str], timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited early: {proc.communicate(timeout=2)}")
        try:
            resp = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1.0)
            if resp.status_code == 200 and resp.json().get("ready") is True:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise TimeoutError("server did not become ready")


def _decode_stereo_24k(path: Path) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "s16le", "-ac", "2", "-ar", "24000", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype="<i2").reshape(-1, 2).astype(np.float64)


def _rms(block: np.ndarray) -> float:
    return float(np.sqrt(np.mean(block * block))) if len(block) else 0.0


@pytest.fixture
def live_server(tmp_path):
    port = _free_port()
    env = dict(os.environ)
    env[DATA_DIR_ENV] = str(tmp_path / "data")
    proc = subprocess.Popen(
        [sys.executable, "-m", "voice_agent", "--fake-models", "--port", str(port)]
        + ["--warm-up-tokens", "0", "--latency-log", str(tmp_path / "turns.jsonl")],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_ready(port, proc)
        yield port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


def _fetch_served(port: int, session_id: str) -> tuple[dict, httpx.Response, httpx.Response]:
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10.0) as client:
        assert client.get("/api/sessions").status_code == 403
        assert client.get("/").status_code == 200
        deadline = time.monotonic() + 60
        detail: dict = {}
        while time.monotonic() < deadline:
            detail = client.get(f"/api/sessions/{session_id}").json()
            if detail["audio"]["compression"]["status"] in ("done", "failed"):
                break
            time.sleep(0.2)
        url = f"/api/sessions/{session_id}/audio"
        part = client.get(url, headers={"Range": "bytes=0-99"})
        return detail, part, client.get(url)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
async def test_fake_models_session_is_recorded_compressed_served_and_aligned(tmp_path, live_server):
    cfg = HarnessConfig(pace=1.0, trailing_silence_ms=800, turn_wait_timeout_s=20.0)
    result = await run_live_ws(f"ws://127.0.0.1:{live_server}/ws", _tone_pcm(1200), cfg)
    detail, part, full = await asyncio.to_thread(_fetch_served, live_server, result.session_id)
    assert detail["audio"]["compression"] == {"status": "done"}, detail["audio"]
    assert detail["audio"]["recorded"] is True and detail["audio"]["formats"] == ["opus"]
    audio_dir = tmp_path / "data" / "sessions" / result.session_id / "audio"
    assert sorted(p.name for p in audio_dir.iterdir()) == ["conversation.opus", "index.json"]
    assert part.status_code == 206 and part.content[:4] == b"OggS" and len(part.content) == 100
    assert full.status_code == 200 and full.headers["content-type"].startswith("audio/ogg")
    opus = audio_dir / "conversation.opus"
    opus.write_bytes(full.content)
    stereo = _decode_stereo_24k(opus)
    assert abs(len(stereo) / 24 - detail["audio"]["duration_ms"]) <= 100
    turns = detail["transcript"]
    users = [t for t in turns if t["speaker"] == "user"]
    agents = [t for t in turns if t["speaker"] == "agent" and "audio_start_ms" in t]
    assert users and agents
    for turn in users:
        assert 0 <= turn["audio_start_ms"] < turn["audio_end_ms"]
        assert (
            turn["audio_start_ms"] - 100
            <= turn["at_ms"]
            <= turn["end_ms"]
            <= turn["audio_end_ms"] + 50
        )
        window = stereo[(turn["audio_start_ms"] + 150) * 24 : (turn["audio_end_ms"] - 150) * 24]
        assert _rms(window[:, 0]) > 500 and _rms(window[:, 1]) < 100
    agent = agents[0]
    window = stereo[(agent["audio_start_ms"] + 100) * 24 : (agent["audio_end_ms"] - 100) * 24]
    assert _rms(window[:, 1]) > 500 and _rms(window[:, 0]) < 100

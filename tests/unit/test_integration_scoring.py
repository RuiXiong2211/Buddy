import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest
from websockets.sync.client import connect

from voice_agent.protocol.codec import (
    FLAG_END_OF_TURN,
    MSG_AUDIO_UP,
    AudioFrame,
    decode_frame,
    encode_frame,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_ready(port: int, proc: subprocess.Popen[str], timeout_s: float = 15.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise RuntimeError(f"server exited early ({proc.returncode}): {out}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as resp:
                if resp.status == 200:
                    break
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.05)
    else:
        raise TimeoutError("server did not become ready")
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2.0) as resp:
        cookie_hdr = resp.headers.get("Set-Cookie", "")
        token = cookie_hdr.split("va_session=", 1)[1].split(";", 1)[0]
        return token


def _http_get_json(port: int, path: str, cookie: str) -> dict:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        headers={"Origin": f"http://127.0.0.1:{port}", "Cookie": f"va_session={cookie}"},
    )
    with urllib.request.urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _make_speech_pcm(seconds: float, *, voiced: bool) -> bytes:
    samples = int(16000 * seconds)
    if not voiced:
        return b"\x00\x00" * samples
    t = np.arange(samples, dtype=np.float64) / 16000.0
    wave = np.sin(2.0 * np.pi * 440.0 * t) * 12000.0
    return wave.astype("<i2").tobytes()


def _send_utterance(ws, seq_start: int, *, voiced_s: float = 0.25, silence_s: float = 0.75) -> int:
    pcm = _make_speech_pcm(voiced_s, voiced=True) + _make_speech_pcm(silence_s, voiced=False)
    seq = seq_start
    chunk_bytes = 512 * 2
    for offset in range(0, len(pcm), chunk_bytes):
        chunk = pcm[offset : offset + chunk_bytes]
        if len(chunk) < chunk_bytes:
            chunk = chunk + b"\x00" * (chunk_bytes - len(chunk))
        seq += 1
        ws.send(
            encode_frame(
                AudioFrame(
                    msg_type=MSG_AUDIO_UP,
                    flags=0,
                    turn_id=0,
                    seq=seq,
                    ts_ms=seq * 32,
                    pcm=chunk,
                )
            )
        )
    return seq


def _drain_agent_turn(ws, *, ctrl_seq: int) -> tuple[list[dict], int]:
    events: list[dict] = []
    audio_count = 0
    for _ in range(200):
        msg = ws.recv(timeout=5.0)
        if isinstance(msg, bytes):
            frame = decode_frame(msg)
            audio_count += 1
            if frame.flags & FLAG_END_OF_TURN:
                ws.send(
                    json.dumps(
                        {
                            "type": "tts.playback_ack",
                            "ctrl_seq": ctrl_seq,
                            "turn_id": frame.turn_id,
                            "played_ms": frame.ts_ms,
                            "last_chunk_idx": frame.seq,
                        }
                    )
                )
            continue
        ev = json.loads(msg)
        events.append(ev)
        if ev.get("type") == "session.state" and ev.get("state") == "active_listening":
            if any(
                e.get("type") == "transcript.final" and e.get("speaker") == "agent" for e in events
            ):
                break
    return events, audio_count


@pytest.mark.unit
def test_cross_process_fake_models_scorecard_and_toastmasters_eval(tmp_path: Path) -> None:
    port = _pick_free_port()
    data_dir = tmp_path / "data"
    env = {**os.environ, "VOICE_AGENT_DATA_DIR": str(data_dir)}
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "voice_agent",
            "--fake-models",
            "--port",
            str(port),
            "--warm-up-tokens",
            "0",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        cookie = _wait_ready(port, proc)
        headers = {"Origin": f"http://127.0.0.1:{port}", "Cookie": f"va_session={cookie}"}

        with connect(f"ws://127.0.0.1:{port}/ws", additional_headers=headers) as ws:
            ws.send(
                json.dumps(
                    {
                        "type": "session.hello",
                        "mode": "new",
                        "session_mode": "system_design",
                        "topic": "Design a rate limiter",
                    }
                )
            )
            welcome = json.loads(ws.recv(timeout=5.0))
            sd_id = welcome["session_id"]
            _drain_agent_turn(ws, ctrl_seq=1)

            seq = 0
            for idx in range(3):
                seq = _send_utterance(ws, seq)
                _drain_agent_turn(ws, ctrl_seq=10 + idx)

            ws.send(json.dumps({"type": "session.end", "ctrl_seq": 99}))
            for _ in range(20):
                raw = ws.recv(timeout=5.0)
                if isinstance(raw, str) and json.loads(raw).get("state") == "ended":
                    break

        deadline = time.monotonic() + 10.0
        sd_rec: dict = {}
        while time.monotonic() < deadline:
            sd_rec = _http_get_json(port, f"/api/sessions/{sd_id}", cookie)
            if sd_rec.get("scorecard", {}).get("status") == "done":
                break
            time.sleep(0.1)
        assert sd_rec["scorecard"]["status"] == "done"
        assert len(sd_rec["scorecard"]["axes"]) == 6
        assert len(sd_rec["scorecard"]["drills"]) == 3

        with connect(f"ws://127.0.0.1:{port}/ws", additional_headers=headers) as ws:
            ws.send(
                json.dumps(
                    {
                        "type": "session.hello",
                        "mode": "new",
                        "session_mode": "toastmasters",
                        "topic": "Night buses",
                        "mode_config": {
                            "preset": "tm_topics",
                            "target_min_s": 60,
                            "target_max_s": 120,
                        },
                    }
                )
            )
            welcome = json.loads(ws.recv(timeout=5.0))
            tm_id = welcome["session_id"]
            assert json.loads(ws.recv(timeout=5.0))["state"] == "active_listening"

            _send_utterance(ws, 0, voiced_s=0.3, silence_s=0.8)
            ws.send(json.dumps({"type": "toastmasters.finish_speech", "ctrl_seq": 1}))
            events, audio_count = _drain_agent_turn(ws, ctrl_seq=2)
            assert any(e.get("type") == "speech.metrics" for e in events)
            assert audio_count > 0

            ws.send(json.dumps({"type": "session.end", "ctrl_seq": 3}))
            for _ in range(20):
                raw = ws.recv(timeout=5.0)
                if isinstance(raw, str) and json.loads(raw).get("state") == "ended":
                    break

        deadline = time.monotonic() + 10.0
        tm_rec: dict = {}
        while time.monotonic() < deadline:
            tm_rec = _http_get_json(port, f"/api/sessions/{tm_id}", cookie)
            if tm_rec.get("written_evaluation", {}).get("status") == "done":
                break
            time.sleep(0.1)
        assert tm_rec["written_evaluation"]["status"] == "done"
        assert tm_rec["speech_eval_delivered"] is True
        assert tm_rec["metrics"]["total_words"] > 0
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)

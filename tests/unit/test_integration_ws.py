import asyncio
import base64
import io
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path

import numpy as np
import pytest
import websockets
from PIL import Image

from voice_agent.models.devfakes import DEFAULT_FINAL_SENTENCE, DEFAULT_LLM_REPLIES
from voice_agent.session.controller import OPENING_USER_PROMPT
from voice_agent.storage import DATA_DIR_ENV, is_valid_session_id

REPO_ROOT = Path(__file__).resolve().parents[2]
WEB_APP_DIR = REPO_ROOT / "web" / "app"
DRIVER_TS = WEB_APP_DIR / "tests" / "integration-driver.ts"
ROLLDOWN_BIN = WEB_APP_DIR / "node_modules" / ".bin" / "rolldown"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _write_voiced_wav(path: Path, *, voiced_ms: int, silence_ms: int) -> None:
    rate = 16000
    voiced_samples = (rate * voiced_ms) // 1000
    silence_samples = (rate * silence_ms) // 1000
    t = np.arange(voiced_samples, dtype=np.float64) / float(rate)
    voiced = np.rint(np.sin(2.0 * math.pi * 440.0 * t) * 8000.0).astype("<i2")
    silence = np.zeros(silence_samples, dtype="<i2")
    pcm = np.concatenate((voiced, silence)).tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)


def _wait_for_health(port: int, proc: subprocess.Popen[str], timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise RuntimeError(f"server exited early ({proc.returncode}):\n{out}\n{err}")
        try:
            req = urllib.request.Request(url, headers={"Host": f"127.0.0.1:{port}"})
            with urllib.request.urlopen(req, timeout=1.0) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("ready") is True:
                        return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.05)
    raise TimeoutError(f"server on port {port} did not become ready within {timeout_s}s")


@pytest.mark.skipif(shutil.which("node") is None, reason="node executable not available")
@pytest.mark.skipif(not ROLLDOWN_BIN.is_file(), reason="web/app/node_modules not installed")
def test_cross_process_python_server_and_node_session_client(tmp_path):
    started_s = time.monotonic()
    port = _free_port()
    data_dir = tmp_path / "data"
    latency_log = tmp_path / "turns.jsonl"
    wav_path = tmp_path / "turn.wav"
    barge_wav_path = tmp_path / "barge.wav"
    bundle_path = tmp_path / "integration-driver.mjs"

    _write_voiced_wav(wav_path, voiced_ms=400, silence_ms=800)
    _write_voiced_wav(barge_wav_path, voiced_ms=300, silence_ms=800)

    build = subprocess.run(
        [
            str(ROLLDOWN_BIN),
            str(DRIVER_TS),
            "-o",
            str(bundle_path),
            "-f",
            "esm",
            "-p",
            "node",
        ],
        cwd=str(WEB_APP_DIR),
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert build.returncode == 0, f"rolldown failed:\n{build.stdout}\n{build.stderr}"

    server_env = dict(os.environ)
    server_env[DATA_DIR_ENV] = str(data_dir)
    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "voice_agent",
            "--fake-models",
            "--port",
            str(port),
            "--latency-log",
            str(latency_log),
        ],
        cwd=str(REPO_ROOT),
        env=server_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_health(port, server_proc)
        run = subprocess.run(
            [
                "node",
                str(bundle_path),
                "--port",
                str(port),
                "--wav",
                str(wav_path),
                "--barge-wav",
                str(barge_wav_path),
                "--web-app-dir",
                str(WEB_APP_DIR),
            ],
            cwd=str(WEB_APP_DIR),
            capture_output=True,
            text=True,
            timeout=24,
        )
        assert run.returncode == 0, f"node driver failed:\n{run.stdout}\n{run.stderr}"
        result = json.loads(run.stdout)
        session_id_live = result["sessionId"]

        index_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/",
            headers={"Host": f"127.0.0.1:{port}"},
        )
        with urllib.request.urlopen(index_req, timeout=5.0) as index_resp:
            set_cookie = index_resp.headers.get("Set-Cookie", "")
        cookie_pair = set_cookie.split(";", 1)[0]
        assert cookie_pair.startswith("va_session=")
        score_deadline = time.monotonic() + 10.0
        scorecard_done = False
        while time.monotonic() < score_deadline:
            detail_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/sessions/{session_id_live}",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Cookie": cookie_pair,
                },
            )
            with urllib.request.urlopen(detail_req, timeout=5.0) as detail_resp:
                detail_body = json.loads(detail_resp.read().decode("utf-8"))
            if detail_body.get("scorecard", {}).get("status") == "done":
                scorecard_done = True
                break
            time.sleep(0.05)
        assert scorecard_done
        _wait_for_health(port, server_proc, timeout_s=10.0)

        chat_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/sessions/{session_id_live}/chat",
            data=json.dumps({"message": "What was my weakest answer?", "thinking": True}).encode(
                "utf-8"
            ),
            headers={
                "Host": f"127.0.0.1:{port}",
                "Origin": f"http://127.0.0.1:{port}",
                "Cookie": cookie_pair,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(chat_req, timeout=5.0) as chat_resp:
            assert chat_resp.status == 200
            chat_sse = chat_resp.read().decode("utf-8")

        hist_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/sessions/{session_id_live}/chat",
            headers={
                "Host": f"127.0.0.1:{port}",
                "Origin": f"http://127.0.0.1:{port}",
                "Cookie": cookie_pair,
            },
        )
        with urllib.request.urlopen(hist_req, timeout=5.0) as hist_resp:
            assert hist_resp.status == 200
            chat_history = json.loads(hist_resp.read().decode("utf-8"))

        gen_topics: list[dict[str, str]] = []
        for _ in range(2):
            gen_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/topics/generate",
                data=json.dumps({"mode": "system_design"}).encode("utf-8"),
                method="POST",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Cookie": cookie_pair,
                    "Content-Type": "application/json",
                },
            )
            with urllib.request.urlopen(gen_req, timeout=5.0) as gen_resp:
                assert gen_resp.status == 200
                gen_topics.append(json.loads(gen_resp.read().decode("utf-8")))
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait(timeout=5)

    elapsed_s = time.monotonic() - started_s
    assert elapsed_s < 25.0

    assert "event: thinking" in chat_sse
    assert "event: answer" in chat_sse
    assert "event: done" in chat_sse
    assert len(chat_history) == 2
    assert chat_history[0]["role"] == "user"
    assert chat_history[1]["role"] == "assistant"
    assert chat_history[1]["thinking"]
    assert "distributed rate limiter" in chat_history[1]["content"].lower()
    assert len(gen_topics) == 2
    assert gen_topics[0]["source"] == "model"
    assert gen_topics[1]["source"] == "model"
    assert gen_topics[0]["topic"] != gen_topics[1]["topic"]
    assert result["healthStatus"] == 200
    assert result["healthBody"] == {"status": "ready", "ready": True, "models": "loaded"}
    assert result["indexStatus"] == 200
    assert result["cookiePresent"] is True
    assert result["errors"] == []
    assert result["finalPartial"] is None

    sent_messages = result["sentMessages"]
    assert sent_messages[0]["type"] == "session.hello"
    assert sent_messages[0]["mode"] == "new"
    assert sent_messages[0]["session_mode"] == "system_design"
    assert any(m["type"] == "ack" for m in sent_messages)

    events = result["receivedEvents"]
    assert events[0]["type"] == "session.welcome"
    assert events[0]["state"] == "active_listening"
    assert events[1]["type"] == "session.state"
    assert events[1]["state"] == "active_listening"

    idx_open_thinking = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "session.state" and e["state"] == "active_thinking"
    )
    idx_open_speaking = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "session.state" and e["state"] == "active_speaking"
    )
    idx_open_partial = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "transcript.partial" and e["speaker"] == "agent" and e.get("turn_id") == 1
    )
    idx_open_final = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "transcript.final" and e["speaker"] == "agent" and e.get("turn_id") == 1
    )
    idx_user_partial = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "transcript.partial" and e["speaker"] == "user"
    )
    idx_user_final = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "transcript.final" and e["speaker"] == "user"
    )
    idx_t2_agent_final = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "transcript.final" and e["speaker"] == "agent" and e.get("turn_id") == 2
    )
    idx_tts_stop = next(i for i, e in enumerate(events) if e["type"] == "tts.stop")
    idx_t3_interrupted = next(
        i
        for i, e in enumerate(events)
        if e["type"] == "transcript.final"
        and e["speaker"] == "agent"
        and e.get("status") == "interrupted"
    )
    idx_paused = next(
        i for i, e in enumerate(events) if e["type"] == "session.state" and e["state"] == "paused"
    )
    idx_ended = next(
        i for i, e in enumerate(events) if e["type"] == "session.state" and e["state"] == "ended"
    )
    assert (
        idx_open_thinking
        < idx_open_speaking
        < idx_open_partial
        < idx_open_final
        < idx_user_partial
        < idx_user_final
        < idx_t2_agent_final
        < idx_tts_stop
        < idx_t3_interrupted
        < idx_paused
        < idx_ended
    )

    assert any(p.startswith("(speech ") for p in result["seenPartials"])
    assert len(result["seenAgentPartials"]) >= 2

    audio_open = result["audioByTurn"]["1"]
    assert audio_open["chunks"] > 0
    assert audio_open["pcmBytes"] > 0
    assert audio_open["sampleRates"] == [24000]
    assert audio_open["eotFrames"] == 1

    audio_t2 = result["audioByTurn"]["2"]
    assert audio_t2["chunks"] > 0
    assert audio_t2["pcmBytes"] > 0
    assert audio_t2["sampleRates"] == [24000]
    assert audio_t2["eotFrames"] == 1

    playback_acks = [m for m in sent_messages if m["type"] == "tts.playback_ack"]
    t1_acks = [a for a in playback_acks if a["turn_id"] == 1]
    assert len(t1_acks) == 1
    assert t1_acks[0]["end_of_turn"] is True
    assert t1_acks[0]["played_ms"] > 0
    assert t1_acks[0]["last_chunk_idx"] is not None

    t2_acks = [a for a in playback_acks if a["turn_id"] == 2]
    assert len(t2_acks) == 1
    assert t2_acks[0]["end_of_turn"] is True
    assert t2_acks[0]["played_ms"] > 0
    assert t2_acks[0]["last_chunk_idx"] is not None

    stops = [e for e in events if e["type"] == "tts.stop"]
    assert len(stops) == 1
    assert stops[0]["turn_id"] == 3
    assert stops[0]["reason"] == "barge_in"

    t3_acks = [a for a in playback_acks if a["turn_id"] == 3]
    assert len(t3_acks) == 1
    assert "end_of_turn" not in t3_acks[0]
    assert t3_acks[0]["played_ms"] > 0

    transcript = result["transcript"]
    assert transcript[0]["speaker"] == "agent"
    assert transcript[0]["turnId"] == 1
    assert transcript[0]["status"] == "final"
    assert transcript[0]["text"] == DEFAULT_LLM_REPLIES[0]

    user_turns = [t for t in transcript if t["speaker"] == "user"]
    assert len(user_turns) >= 3
    assert all(t["text"] == DEFAULT_FINAL_SENTENCE for t in user_turns)

    t2_agent = next(t for t in transcript if t["speaker"] == "agent" and t["turnId"] == 2)
    assert t2_agent["status"] == "final"
    assert t2_agent["text"] == DEFAULT_LLM_REPLIES[1]

    t3_agent = next(t for t in transcript if t["speaker"] == "agent" and t["turnId"] == 3)
    assert t3_agent["status"] == "interrupted"
    assert t3_agent["playedMs"] == t3_acks[0]["played_ms"]
    assert 0 < len(t3_agent["text"]) < len(DEFAULT_LLM_REPLIES[2])
    assert DEFAULT_LLM_REPLIES[2].startswith(t3_agent["text"])

    states = [e["state"] for e in events if e["type"] == "session.state"]
    assert states[-3:] == ["paused", "active_listening", "ended"]

    latency_rows = [json.loads(line) for line in latency_log.read_text().splitlines() if line]
    assert len(latency_rows) >= 4
    assert latency_rows[0]["opening"] is True
    assert latency_rows[0]["end_of_speech_s"] is None
    assert latency_rows[0]["end_of_speech_to_first_audio_ms"] is None
    assert all(row["opening"] is False for row in latency_rows[1:])
    assert any(row["status"] == "interrupted" for row in latency_rows)

    session_id = result["sessionId"]
    assert is_valid_session_id(session_id)
    saved_path = data_dir / "sessions" / session_id / "session.json"
    assert saved_path.is_file()
    saved = json.loads(saved_path.read_text(encoding="utf-8"))
    assert saved["schema_version"] == 1
    assert saved["id"] == session_id
    assert saved["mode"] == "system_design"
    assert saved["title"] == "Distributed rate limiter"
    assert saved["status"] == "ended"
    assert saved["ended_at"] is not None
    assert saved["diagram_analysis"] == {"status": "none"}
    assert saved["turns"] == len(saved["transcript"])
    assert len(saved["transcript"]) == len(transcript)
    assert all(OPENING_USER_PROMPT not in item["text"] for item in saved["transcript"])
    assert saved["transcript"][0]["speaker"] == "agent"
    assert saved["transcript"][0]["text"] == DEFAULT_LLM_REPLIES[0]
    saved_t3 = next(
        item for item in saved["transcript"] if item["speaker"] == "agent" and item["turn_id"] == 3
    )
    assert saved_t3["status"] == "interrupted"
    assert saved_t3["played_ms"] == t3_acks[0]["played_ms"]


def _make_small_png_b64() -> str:
    img = Image.new("RGB", (64, 48), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_cross_process_diagram_analysis_and_second_voice_session(tmp_path):
    port = _free_port()
    data_dir = tmp_path / "data"
    latency_log = tmp_path / "turns.jsonl"
    server_env = dict(os.environ)
    server_env[DATA_DIR_ENV] = str(data_dir)
    server_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "voice_agent",
            "--fake-models",
            "--port",
            str(port),
            "--latency-log",
            str(latency_log),
        ],
        cwd=str(REPO_ROOT),
        env=server_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_health(port, server_proc)
        index_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/",
            headers={"Host": f"127.0.0.1:{port}"},
        )
        with urllib.request.urlopen(index_req, timeout=5.0) as index_resp:
            cookie_pair = index_resp.headers.get("Set-Cookie", "").split(";", 1)[0]
        assert cookie_pair.startswith("va_session=")
        ws_headers = {
            "Origin": f"http://127.0.0.1:{port}",
            "Cookie": cookie_pair,
        }
        http_headers = {
            "Host": f"127.0.0.1:{port}",
            "Origin": f"http://127.0.0.1:{port}",
            "Cookie": cookie_pair,
            "Content-Type": "application/json",
        }

        async def run_first_session() -> str:
            async with websockets.connect(
                f"ws://127.0.0.1:{port}/ws",
                additional_headers=ws_headers,
            ) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "session.hello",
                            "mode": "new",
                            "session_mode": "system_design",
                            "topic": "Design a distributed cache",
                        }
                    )
                )
                welcome = json.loads(await ws.recv())
                assert welcome["type"] == "session.welcome"
                sid = str(welcome["session_id"])

                put_req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/sessions/{sid}/workspace",
                    data=json.dumps(
                        {
                            "notes": "Consistent hashing ring with Redis shards",
                            "diagram": None,
                            "diagram_png": _make_small_png_b64(),
                        }
                    ).encode("utf-8"),
                    headers=http_headers,
                    method="PUT",
                )

                def _put_workspace() -> int:
                    with urllib.request.urlopen(put_req, timeout=5.0) as put_resp:
                        return int(put_resp.status)

                assert await asyncio.to_thread(_put_workspace) == 204

                await ws.send(json.dumps({"type": "session.end", "ctrl_seq": 1}))
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    try:
                        raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
                    except (TimeoutError, websockets.ConnectionClosed):
                        break
                    if isinstance(raw, str):
                        msg = json.loads(raw)
                        if msg.get("type") == "session.state" and msg.get("state") == "ended":
                            break
                return sid

        sid = asyncio.run(run_first_session())

        detail: dict[str, object] | None = None
        deadline = time.monotonic() + 10.0
        while time.monotonic() < deadline:
            get_req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/sessions/{sid}",
                headers={
                    "Host": f"127.0.0.1:{port}",
                    "Origin": f"http://127.0.0.1:{port}",
                    "Cookie": cookie_pair,
                },
            )
            with urllib.request.urlopen(get_req, timeout=5.0) as get_resp:
                body = json.loads(get_resp.read().decode("utf-8"))
            if body.get("diagram_analysis", {}).get("status") == "done":
                detail = body
                break
            time.sleep(0.05)

        assert detail is not None
        analysis = detail["diagram_analysis"]
        assert isinstance(analysis, dict)
        assert analysis["status"] == "done"
        assert "Consistent hashing ring with Redis shards" in str(analysis["text"])

        _wait_for_health(port, server_proc, timeout_s=5.0)

        async def run_second_session() -> str:
            async with websockets.connect(
                f"ws://127.0.0.1:{port}/ws",
                additional_headers=ws_headers,
            ) as ws:
                await ws.send(
                    json.dumps(
                        {
                            "type": "session.hello",
                            "mode": "new",
                            "session_mode": "system_design",
                            "topic": "Design a notification service",
                        }
                    )
                )
                welcome = json.loads(await ws.recv())
                assert welcome["type"] == "session.welcome"
                sid2 = str(welcome["session_id"])
                await ws.send(json.dumps({"type": "session.end", "ctrl_seq": 1}))
                return sid2

        sid2 = asyncio.run(run_second_session())
        assert sid2 != sid
    finally:
        server_proc.terminate()
        try:
            server_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server_proc.kill()
            server_proc.wait(timeout=5)

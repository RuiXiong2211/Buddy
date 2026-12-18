import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import websockets
from websockets.typing import Origin


def _pick_port() -> int:
    for port in range(8820, 8890):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port in 8820-8889")


def _wait_health(
    base_url: str,
    expected_status: int,
    proc: subprocess.Popen[bytes] | None = None,
    timeout_s: float = 15.0,
) -> httpx.Response:
    deadline = time.monotonic() + timeout_s
    last_info = ""
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            out, err = proc.communicate(timeout=2)
            raise AssertionError(
                f"server exited early ({proc.returncode}): {out.decode()} {err.decode()}"
            )
        try:
            with httpx.Client(trust_env=False, timeout=2.0) as client:
                resp = client.get(f"{base_url}/health")
            if resp.status_code == expected_status:
                return resp
            last_info = f"status={resp.status_code} body={resp.text}"
        except Exception as exc:
            last_info = repr(exc)
        time.sleep(0.1)
    raise AssertionError(f"health did not reach {expected_status} in {timeout_s}s: {last_info}")


async def _ws_expect_unloaded(ws_url: str, origin: str, cookie: str) -> None:
    async with websockets.connect(
        ws_url,
        origin=Origin(origin),
        additional_headers={"Cookie": cookie},
    ) as ws:
        try:
            await asyncio.wait_for(ws.recv(), timeout=3.0)
            raise AssertionError("expected websocket close 4003")
        except websockets.exceptions.ConnectionClosed as closed:
            assert closed.rcvd is not None
            assert closed.rcvd.code == 4003
            assert closed.rcvd.reason == "models_unloaded"


async def _ws_run_short_session(ws_url: str, origin: str, cookie: str) -> None:
    async with websockets.connect(
        ws_url,
        origin=Origin(origin),
        additional_headers={"Cookie": cookie},
    ) as ws:
        await ws.send(
            json.dumps(
                {
                    "type": "session.hello",
                    "mode": "new",
                    "session_mode": "system_design",
                    "topic": "URL shortener",
                }
            )
        )
        welcome = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
        assert welcome["type"] == "session.welcome"
        await ws.send(json.dumps({"type": "session.end"}))
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except websockets.exceptions.ConnectionClosed:
                break
            if isinstance(raw, str):
                msg = json.loads(raw)
                if msg.get("type") == "session.state" and msg.get("state") == "ended":
                    break


def test_fake_models_server_unload_refusal_reload_and_session(tmp_path: Path):
    port = _pick_port()
    base_url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/ws"
    env = os.environ.copy()
    env["VOICE_AGENT_DATA_DIR"] = str(tmp_path / "data")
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
            "--latency-log",
            str(tmp_path / "turns.jsonl"),
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        health_ready = _wait_health(base_url, 200, proc=proc)
        assert health_ready.json()["models"] == "loaded"

        with httpx.Client(base_url=base_url, timeout=5.0, trust_env=False) as client:
            index = client.get("/")
            assert index.status_code == 200
            cookie_val = client.cookies.get("va_session")
            assert cookie_val
            headers = {"Origin": base_url}

            models_initial = client.get("/api/models", headers=headers)
            assert models_initial.status_code == 200
            assert models_initial.json()["state"] == "loaded"
            assert models_initial.json()["load_count"] == 1

            unloaded = client.post("/api/models/unload", headers=headers)
            assert unloaded.status_code == 200
            assert unloaded.json()["state"] == "unloaded"
            assert unloaded.json()["unload_count"] == 1

            health_unloaded = client.get("/health")
            assert health_unloaded.status_code == 503
            assert health_unloaded.json()["models"] == "unloaded"
            assert health_unloaded.json()["reason"] == "models_unloaded"

            topic_refused = client.post(
                "/api/topics/generate",
                headers=headers,
                json={"mode": "system_design"},
            )
            assert topic_refused.status_code == 503
            assert topic_refused.json()["code"] == "models_unloaded"

            asyncio.run(_ws_expect_unloaded(ws_url, base_url, f"va_session={cookie_val}"))

            reloading = client.post("/api/models/load", headers=headers)
            assert reloading.status_code in (200, 202)
            _wait_health(base_url, 200)

            models_reloaded = client.get("/api/models", headers=headers)
            assert models_reloaded.status_code == 200
            assert models_reloaded.json()["state"] == "loaded"
            assert models_reloaded.json()["load_count"] == 2

            asyncio.run(_ws_run_short_session(ws_url, base_url, f"va_session={cookie_val}"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=8.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)

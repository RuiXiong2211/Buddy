import asyncio
import base64
import json
import time
from typing import Any

import pytest
from starlette.testclient import TestClient

from voice_agent.app_main import ModelBundle, create_server_app
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http import SESSION_COOKIE_NAME, create_app
from voice_agent.models.fake_vlm import FakeDiagramAnalyzer
from voice_agent.models.fakes import FakeFinalSTT, FakeLLM, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.protocol.codec import MSG_AUDIO_UP, AudioFrame, decode_frame, encode_frame
from voice_agent.session.controller import OPENING_USER_PROMPT
from voice_agent.storage import (
    MAX_DIAGRAM_PNG_BYTES,
    MAX_WORKSPACE_BODY_BYTES,
    PNG_SIGNATURE,
    SCHEMA_VERSION,
    SessionStore,
    default_diagram_analysis,
)

pytestmark = pytest.mark.unit

BASE_URL = "http://127.0.0.1:8765"
ORIGIN_HEADERS = {"Origin": BASE_URL}
WS_HEADERS = {
    "Host": "127.0.0.1:8765",
    "Origin": BASE_URL,
    "Cookie": "va_session=tok",
}
TINY_PNG = (
    PNG_SIGNATURE
    + b"\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    + b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xff\xff?\x00\x05\xfe\x02\xfeA\xe2%\x90"
    + b"\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _seed_session(
    store: SessionStore,
    sid: str,
    *,
    mode: str = "system_design",
    title: str = "Design a cache",
    started_at: str = "2026-12-10T10:00:00.000000Z",
    status: str = "ended",
) -> None:
    store.save_session(
        {
            "schema_version": SCHEMA_VERSION,
            "id": sid,
            "mode": mode,
            "title": title,
            "topic": title,
            "started_at": started_at,
            "ended_at": "2026-12-10T10:05:00.000000Z" if status == "ended" else None,
            "active_duration_ms": 300000,
            "status": status,
            "turns": 1,
            "transcript": [
                {
                    "speaker": "user",
                    "text": "Use Redis.",
                    "status": "final",
                    "turn_id": 1,
                    "played_ms": None,
                    "at_ms": 500,
                }
            ],
            "diagram_analysis": default_diagram_analysis(),
        }
    )


def _receive_and_ack(ws: Any) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    eot: AudioFrame | None = None
    for _ in range(120):
        raw = ws.receive()
        if raw.get("text") is not None:
            events.append(json.loads(raw["text"]))
        elif raw.get("bytes") is not None:
            frame = decode_frame(raw["bytes"])
            if frame.end_of_turn:
                eot = frame
                break
    assert eot is not None
    ws.send_json(
        {
            "type": "tts.playback_ack",
            "turn_id": eot.turn_id,
            "played_ms": eot.ts_ms,
            "last_chunk_idx": eot.seq,
        }
    )
    for _ in range(80):
        raw = ws.receive()
        if raw.get("text") is not None:
            ev = json.loads(raw["text"])
            events.append(ev)
            if ev.get("type") == "session.state" and ev.get("state") == "active_listening":
                return events
    raise AssertionError("did not return to active_listening")


def _make_fake_bundle_factory():
    async def factory() -> ModelBundle:
        worker = GpuWorker()
        return ModelBundle(
            worker=worker,
            vad=FakeVAD([0.9] * 5 + [0.1] * 24),
            streaming_stt=FakeStreamingSTT(worker, words=("use", "redis")),
            final_stt=FakeFinalSTT(worker, transcripts=("Use Redis with replication.",)),
            llm=FakeLLM(
                worker,
                responses=(
                    "Design a URL shortener. Where do you start?",
                    "Good call on Redis. What about persistence?",
                ),
            ),
            tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
        )

    return factory


def test_middleware_enforces_origin_and_cookie_for_put_delete_and_diagram_png(tmp_path):
    store = SessionStore(tmp_path)
    sid = "20261210T100000Z-auth01"
    _seed_session(store, sid)
    store.save_workspace(sid, notes="n", diagram=None, diagram_png=TINY_PNG)
    app = create_app(session_token="secret-tok", session_store=store)

    client_no_cookie = TestClient(app, base_url=BASE_URL)
    assert client_no_cookie.get("/api/sessions").status_code == 403
    assert client_no_cookie.get(f"/api/sessions/{sid}/diagram.png").status_code == 403
    assert (
        client_no_cookie.put(
            f"/api/sessions/{sid}/workspace",
            json={"notes": "x", "diagram": None},
            headers=ORIGIN_HEADERS,
        ).status_code
        == 403
    )
    assert (
        client_no_cookie.delete(f"/api/sessions/{sid}", headers=ORIGIN_HEADERS).status_code == 403
    )

    client_bad_cookie = TestClient(app, base_url=BASE_URL)
    client_bad_cookie.cookies.set(SESSION_COOKIE_NAME, "wrong-tok")
    assert (
        client_bad_cookie.put(
            f"/api/sessions/{sid}/workspace",
            json={"notes": "x", "diagram": None},
            headers=ORIGIN_HEADERS,
        ).status_code
        == 403
    )
    assert (
        client_bad_cookie.delete(f"/api/sessions/{sid}", headers=ORIGIN_HEADERS).status_code == 403
    )

    client = TestClient(app, base_url=BASE_URL)
    assert client.get("/").status_code == 200
    assert (
        client.put(
            f"/api/sessions/{sid}/workspace", json={"notes": "x", "diagram": None}
        ).status_code
        == 403
    )
    assert (
        client.put(
            f"/api/sessions/{sid}/workspace",
            json={"notes": "x", "diagram": None},
            headers={"Origin": "http://evil.example"},
        ).status_code
        == 403
    )
    assert client.delete(f"/api/sessions/{sid}").status_code == 403
    assert (
        client.delete(f"/api/sessions/{sid}", headers={"Origin": "http://evil.example"}).status_code
        == 403
    )

    assert client.get(f"/api/sessions/{sid}/diagram.png").status_code == 200
    assert (
        client.put(
            f"/api/sessions/{sid}/workspace",
            json={"notes": "saved", "diagram": {"v": 1}},
            headers=ORIGIN_HEADERS,
        ).status_code
        == 204
    )
    assert client.delete(f"/api/sessions/{sid}", headers=ORIGIN_HEADERS).status_code == 204


def test_sessions_rest_api_crud_validation_size_limits_and_diagram_png(tmp_path):
    store = SessionStore(tmp_path)
    s1 = "20261210T090000Z-api001"
    s2 = "20261210T100000Z-api002"
    _seed_session(
        store, s1, mode="toastmasters", title="Night buses", started_at="2026-12-10T09:00:00Z"
    )
    _seed_session(
        store, s2, mode="system_design", title="Rate limiter", started_at="2026-12-10T10:00:00Z"
    )

    app = create_app(session_token="tok", session_store=store)
    client = TestClient(app, base_url=BASE_URL)
    client.get("/")

    resp = client.get("/api/sessions")
    assert resp.status_code == 200
    assert [item["id"] for item in resp.json()] == [s2, s1]

    assert [item["id"] for item in client.get("/api/sessions?mode=system_design").json()] == [s2]
    assert [item["id"] for item in client.get("/api/sessions?mode=toastmasters").json()] == [s1]
    assert client.get("/api/sessions?mode=invalid").status_code == 400

    assert client.get("/api/sessions/bad-id").status_code == 400
    assert client.get("/api/sessions/20261210T100000Z-zzzzzz").status_code == 404
    assert client.get(f"/api/sessions/{s2}/diagram.png").status_code == 404

    detail = client.get(f"/api/sessions/{s2}").json()
    assert detail["notes"] == ""
    assert detail["diagram"] is None
    assert detail["has_diagram_png"] is False
    assert detail["diagram_analysis"] == {"status": "none"}

    b64_png = base64.b64encode(TINY_PNG).decode("ascii")
    put_resp = client.put(
        f"/api/sessions/{s2}/workspace",
        json={"notes": "My notes", "diagram": {"shapes": []}, "diagram_png": b64_png},
        headers=ORIGIN_HEADERS,
    )
    assert put_resp.status_code == 204

    detail_after = client.get(f"/api/sessions/{s2}").json()
    assert detail_after["notes"] == "My notes"
    assert detail_after["diagram"] == {"shapes": []}
    assert detail_after["has_diagram_png"] is True

    png_resp = client.get(f"/api/sessions/{s2}/diagram.png")
    assert png_resp.status_code == 200
    assert png_resp.headers["content-type"] == "image/png"
    assert png_resp.content == TINY_PNG

    assert (
        client.put(
            f"/api/sessions/{s2}/workspace",
            json={"notes": "x", "diagram": None, "diagram_png": f"data:image/png;base64,{b64_png}"},
            headers=ORIGIN_HEADERS,
        ).status_code
        == 400
    )
    not_png = base64.b64encode(b"not a png file").decode("ascii")
    assert (
        client.put(
            f"/api/sessions/{s2}/workspace",
            json={"notes": "x", "diagram": None, "diagram_png": not_png},
            headers=ORIGIN_HEADERS,
        ).status_code
        == 400
    )
    assert (
        client.put(
            "/api/sessions/20261210T100000Z-zzzzzz/workspace",
            json={"notes": "x", "diagram": None},
            headers=ORIGIN_HEADERS,
        ).status_code
        == 404
    )

    oversized_body = b'{"notes":"' + b"a" * (MAX_WORKSPACE_BODY_BYTES + 16) + b'","diagram":null}'
    assert (
        client.put(
            f"/api/sessions/{s2}/workspace",
            content=oversized_body,
            headers={**ORIGIN_HEADERS, "Content-Type": "application/json"},
        ).status_code
        == 413
    )

    oversized_png = base64.b64encode(PNG_SIGNATURE + b"\x00" * MAX_DIAGRAM_PNG_BYTES).decode(
        "ascii"
    )
    assert (
        client.put(
            f"/api/sessions/{s2}/workspace",
            json={"notes": "ok", "diagram": None, "diagram_png": oversized_png},
            headers=ORIGIN_HEADERS,
        ).status_code
        == 413
    )

    assert client.delete(f"/api/sessions/{s2}", headers=ORIGIN_HEADERS).status_code == 204
    assert client.get(f"/api/sessions/{s2}").status_code == 404
    assert client.get(f"/api/sessions/{s2}/diagram.png").status_code == 404
    assert client.delete(f"/api/sessions/{s2}", headers=ORIGIN_HEADERS).status_code == 404


def test_ws_turn_persists_to_disk_blocks_live_delete_and_second_server_lists_and_recovers(
    tmp_path,
):
    data_dir = tmp_path / "data"

    async def _blocking_analyzer():
        await asyncio.Event().wait()
        return FakeDiagramAnalyzer()

    app1 = create_server_app(
        models_factory=_make_fake_bundle_factory(),
        analyzer_factory=_blocking_analyzer,
        available_memory_gb_fn=lambda: 16.0,
        latency_log_path=tmp_path / "turns1.jsonl",
        low_power_checker=lambda: False,
        session_token="tok",
        data_dir=data_dir,
    )
    b64_png = base64.b64encode(TINY_PNG).decode("ascii")

    with TestClient(app1, base_url=BASE_URL) as client1:
        client1.get("/")
        with client1.websocket_connect("/ws", headers=WS_HEADERS) as ws_drop:
            ws_drop.send_json(
                {
                    "type": "session.hello",
                    "mode": "new",
                    "session_mode": "toastmasters",
                    "topic": "Unfinished speech",
                }
            )
            drop_welcome = ws_drop.receive_json()
            abandoned_sid = drop_welcome["session_id"]
            assert ws_drop.receive_json()["state"] == "active_listening"

        with client1.websocket_connect("/ws", headers=WS_HEADERS) as ws:
            ws.send_json(
                {
                    "type": "session.hello",
                    "mode": "new",
                    "session_mode": "system_design",
                    "topic": "URL shortener",
                }
            )
            welcome = ws.receive_json()
            sid = welcome["session_id"]
            assert ws.receive_json()["state"] == "active_listening"
            _receive_and_ack(ws)

            assert client1.delete(f"/api/sessions/{sid}", headers=ORIGIN_HEADERS).status_code == 409

            for seq in range(1, 49):
                frame = AudioFrame(MSG_AUDIO_UP, 0, seq, 0, (seq - 1) * 20, b"\x00" * 640)
                ws.send_bytes(encode_frame(frame))
            _receive_and_ack(ws)

            put = client1.put(
                f"/api/sessions/{sid}/workspace",
                json={"notes": "Base62 keys", "diagram": {"v": 1}, "diagram_png": b64_png},
                headers=ORIGIN_HEADERS,
            )
            assert put.status_code == 204

            ws.send_json({"type": "session.end", "ctrl_seq": 99})
            while True:
                ev = ws.receive_json()
                if ev.get("type") == "session.state" and ev.get("state") == "ended":
                    break

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            detail = client1.get(f"/api/sessions/{sid}").json()
            if detail.get("diagram_analysis", {}).get("status") in ("pending", "running"):
                break
            time.sleep(0.02)

    app2 = create_server_app(
        models_factory=_make_fake_bundle_factory(),
        latency_log_path=tmp_path / "turns2.jsonl",
        low_power_checker=lambda: False,
        session_token="tok",
        data_dir=data_dir,
    )
    with TestClient(app2, base_url=BASE_URL) as client2:
        client2.get("/")
        listed = client2.get("/api/sessions").json()
        by_id = {item["id"]: item for item in listed}
        assert sid in by_id
        assert by_id[sid]["status"] == "ended"
        assert by_id[sid]["title"] == "URL shortener"
        assert abandoned_sid in by_id
        assert by_id[abandoned_sid]["status"] == "abandoned"

        detail = client2.get(f"/api/sessions/{sid}").json()
        assert detail["notes"] == "Base62 keys"
        assert detail["diagram"] == {"v": 1}
        assert detail["has_diagram_png"] is True
        assert detail["diagram_analysis"] == {"status": "failed", "error": "interrupted"}
        assert len(detail["transcript"]) == 3
        assert all(OPENING_USER_PROMPT not in t["text"] for t in detail["transcript"])
        assert [t["speaker"] for t in detail["transcript"]] == ["agent", "user", "agent"]

        png_resp = client2.get(f"/api/sessions/{sid}/diagram.png")
        assert png_resp.status_code == 200
        assert png_resp.content == TINY_PNG


def test_delete_detached_grace_held_and_paused_sessions_succeeds_immediately(tmp_path):
    data_dir = tmp_path / "data"
    app = create_server_app(
        models_factory=_make_fake_bundle_factory(),
        latency_log_path=tmp_path / "turns.jsonl",
        low_power_checker=lambda: False,
        session_token="tok",
        grace_timeout_s=60.0,
        data_dir=data_dir,
    )
    with TestClient(app, base_url=BASE_URL) as client:
        client.get("/")

        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
            ws.send_json(
                {
                    "type": "session.hello",
                    "mode": "new",
                    "session_mode": "toastmasters",
                    "topic": "Grace drop topic",
                }
            )
            sid1 = ws.receive_json()["session_id"]
            assert ws.receive_json()["state"] == "active_listening"
            assert client.delete(f"/api/sessions/{sid1}", headers=ORIGIN_HEADERS).status_code == 409

        assert app.state.ws_manager.active_session_id == sid1
        resp1 = client.delete(f"/api/sessions/{sid1}", headers=ORIGIN_HEADERS)
        assert resp1.status_code == 204
        assert app.state.ws_manager.active_session_id is None
        assert client.get(f"/api/sessions/{sid1}").status_code == 404
        assert not (data_dir / "sessions" / sid1).exists()

        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws2:
            ws2.send_json(
                {
                    "type": "session.hello",
                    "mode": "new",
                    "session_mode": "toastmasters",
                    "topic": "Paused drop topic",
                }
            )
            sid2 = ws2.receive_json()["session_id"]
            assert ws2.receive_json()["state"] == "active_listening"
            ws2.send_json({"type": "session.pause", "ctrl_seq": 1})
            while True:
                ev = ws2.receive_json()
                if ev.get("type") == "session.state" and ev.get("state") == "paused":
                    break
            assert client.delete(f"/api/sessions/{sid2}", headers=ORIGIN_HEADERS).status_code == 409

        resp2 = client.delete(f"/api/sessions/{sid2}", headers=ORIGIN_HEADERS)
        assert resp2.status_code == 204
        assert app.state.ws_manager.active_session_id is None
        assert client.get(f"/api/sessions/{sid2}").status_code == 404

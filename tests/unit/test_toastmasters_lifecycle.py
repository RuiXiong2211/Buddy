import json
import logging
import time

import pytest
from starlette.testclient import TestClient

from voice_agent.app_main import ModelBundle, create_server_app
from voice_agent.config import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.app import create_app
from voice_agent.http.ws import WebSocketSessionManager
from voice_agent.models.fakes import (
    FakeFinalSTT,
    FakeLLM,
    FakeStreamingSTT,
    FakeTTS,
    FakeVAD,
)
from voice_agent.protocol.codec import MSG_AUDIO_UP, AudioFrame, encode_frame
from voice_agent.storage import SessionStore

pytestmark = pytest.mark.unit

BASE_URL = "http://127.0.0.1:8765"
ORIGIN_HEADERS = {"Origin": BASE_URL}
WS_HEADERS = {
    "Host": "127.0.0.1:8765",
    "Origin": BASE_URL,
    "Cookie": "va_session=tok",
}


def _make_bundle(worker: GpuWorker, *, vad_probs=None, transcripts=("Good evening everyone.",)):
    return ModelBundle(
        worker=worker,
        vad=FakeVAD(vad_probs if vad_probs is not None else [0.05] * 60),
        streaming_stt=FakeStreamingSTT(worker, words=("good", "evening")),
        final_stt=FakeFinalSTT(worker, transcripts=transcripts),
        llm=FakeLLM(worker, responses=("Should never be called.",)),
        tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
    )


def _send_audio_frames(ws, count: int) -> None:
    for seq in range(1, count + 1):
        frame = AudioFrame(
            msg_type=MSG_AUDIO_UP,
            flags=0,
            seq=seq,
            turn_id=0,
            ts_ms=(seq - 1) * 20,
            pcm=b"\x00" * 640,
        )
        ws.send_bytes(encode_frame(frame))


def test_grace_expiry_marks_empty_session_abandoned_clears_active_deletes_204_no_error_logs(
    tmp_path, caplog
):
    store = SessionStore(tmp_path)
    with GpuWorker() as worker:
        bundle = _make_bundle(worker)
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            grace_timeout_s=0.1,
            session_store=store,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with caplog.at_level(logging.ERROR):
            with TestClient(app, base_url=BASE_URL) as client:
                client.get("/")
                with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                    ws.send_json(
                        {"type": "session.hello", "mode": "new", "session_mode": "toastmasters"}
                    )
                    welcome = ws.receive_json()
                    sid = welcome["session_id"]
                    assert ws.receive_json()["state"] == "active_listening"

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    record = store.get_session(sid)
                    if manager.active_session_id is None and record is not None:
                        if record["status"] == "abandoned":
                            break
                    time.sleep(0.02)

                assert manager.active_session_id is None
                record = store.get_session(sid)
                assert record is not None
                assert record["status"] == "abandoned"
                assert record["title"] == "Toastmasters speech"
                assert (
                    client.delete(f"/api/sessions/{sid}", headers=ORIGIN_HEADERS).status_code == 204
                )
                assert store.get_session(sid) is None

    assert [r for r in caplog.records if r.levelno >= logging.ERROR] == []


def test_explicit_pause_stays_paused_and_delete_returns_409_while_attached(tmp_path):
    store = SessionStore(tmp_path)
    with GpuWorker() as worker:
        bundle = _make_bundle(worker)
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            grace_timeout_s=0.1,
            session_store=store,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with TestClient(app, base_url=BASE_URL) as client:
            client.get("/")
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                ws.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "toastmasters"}
                )
                sid = ws.receive_json()["session_id"]
                assert ws.receive_json()["state"] == "active_listening"

                ws.send_json({"type": "session.pause", "ctrl_seq": 1})
                assert ws.receive_json()["state"] == "paused"

                record = store.get_session(sid)
                assert record is not None
                assert record["status"] == "paused"
                assert manager.active_session_id == sid
                assert (
                    client.delete(f"/api/sessions/{sid}", headers=ORIGIN_HEADERS).status_code == 409
                )

                ws.send_json({"type": "session.end", "ctrl_seq": 2})
                assert ws.receive_json()["state"] == "ended"


def test_eviction_and_shutdown_mark_empty_sessions_abandoned(tmp_path):
    data_dir = tmp_path / "data"
    store = SessionStore(data_dir)

    async def factory() -> ModelBundle:
        return _make_bundle(GpuWorker())

    app = create_server_app(
        models_factory=factory,
        latency_log_path=tmp_path / "turns.jsonl",
        low_power_checker=lambda: False,
        session_token="tok",
        data_dir=data_dir,
    )
    with TestClient(app, base_url=BASE_URL) as client:
        client.get("/")
        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws1:
            ws1.send_json({"type": "session.hello", "mode": "new", "session_mode": "toastmasters"})
            sid1 = ws1.receive_json()["session_id"]
            assert ws1.receive_json()["state"] == "active_listening"
            ws1.send_json({"type": "session.pause", "ctrl_seq": 1})
            assert ws1.receive_json()["state"] == "paused"

        rec1_paused = store.get_session(sid1)
        assert rec1_paused is not None
        assert rec1_paused["status"] == "paused"

        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws2:
            ws2.send_json({"type": "session.hello", "mode": "new", "session_mode": "toastmasters"})
            sid2 = ws2.receive_json()["session_id"]
            assert ws2.receive_json()["state"] == "active_listening"
            rec1_evicted = store.get_session(sid1)
            assert rec1_evicted is not None
            assert rec1_evicted["status"] == "abandoned"
            ws2.send_json({"type": "session.pause", "ctrl_seq": 1})
            assert ws2.receive_json()["state"] == "paused"

    rec2_shutdown = store.get_session(sid2)
    assert rec2_shutdown is not None
    assert rec2_shutdown["status"] == "abandoned"


def test_unknown_ws_message_logs_warning_with_type_and_session_id(tmp_path, caplog):
    store = SessionStore(tmp_path)
    with GpuWorker() as worker:
        bundle = _make_bundle(worker)
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            session_store=store,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with caplog.at_level(logging.WARNING, logger="voice_agent.http.ws"):
            with TestClient(app, base_url=BASE_URL) as client:
                with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                    ws.send_json(
                        {"type": "session.hello", "mode": "new", "session_mode": "toastmasters"}
                    )
                    sid = ws.receive_json()["session_id"]
                    assert ws.receive_json()["state"] == "active_listening"

                    ws.send_json({"type": "mystery.event", "secret": "do-not-log"})
                    err = ws.receive_json()
                    assert err["type"] == "error"
                    assert err["code"] == "unknown_message"

                    ws.send_json({"type": "session.end", "ctrl_seq": 1})
                    assert ws.receive_json()["state"] == "ended"

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("mystery.event" in msg and sid in msg for msg in warnings)
    assert all("do-not-log" not in msg for msg in warnings)


def test_finish_speech_with_zero_utterances_returns_info_no_llm_no_audio_nothing_fabricated(
    tmp_path,
):
    store = SessionStore(tmp_path)
    with GpuWorker() as worker:
        bundle = _make_bundle(worker, vad_probs=[0.05] * 60)
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            session_store=store,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                ws.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "toastmasters"}
                )
                sid = ws.receive_json()["session_id"]
                assert ws.receive_json()["state"] == "active_listening"

                _send_audio_frames(ws, 30)
                ws.send_json(
                    {"type": "toastmasters.finish_speech", "ctrl_seq": 1, "last_audio_seq": 30}
                )
                metrics_msg = ws.receive_json()
                assert metrics_msg["type"] == "speech.metrics"
                assert metrics_msg["metrics"]["total_words"] == 0
                reply = ws.receive_json()
                assert reply == {
                    "type": "info",
                    "code": "no_speech",
                    "message": "You did not speak, so there is nothing to evaluate.",
                }

                ws.send_json({"type": "session.end", "ctrl_seq": 2, "last_audio_seq": 30})
                assert ws.receive_json()["state"] == "ended"

        assert isinstance(bundle.llm, FakeLLM)
        assert bundle.llm.calls == []
        assert isinstance(bundle.tts, FakeTTS)
        assert bundle.tts.calls == []
        record = store.get_session(sid)
        assert record is not None
        assert record["status"] == "ended"
        assert record["turns"] == 0
        assert record["transcript"] == []


def test_finish_speech_with_utterances_delivers_metrics_and_spoken_evaluation(tmp_path):
    store = SessionStore(tmp_path)
    with GpuWorker() as worker:
        bundle = _make_bundle(
            worker,
            vad_probs=[0.9] * 6 + [0.05] * 40,
            transcripts=("Night buses keep cities moving.",),
        )
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            session_store=store,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                ws.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "toastmasters"}
                )
                sid = ws.receive_json()["session_id"]
                assert ws.receive_json()["state"] == "active_listening"

                _send_audio_frames(ws, 40)
                ws.send_json(
                    {"type": "toastmasters.finish_speech", "ctrl_seq": 1, "last_audio_seq": 40}
                )
                seen_metrics = False
                seen_audio = False
                seen_agent_final = False
                for _ in range(80):
                    raw = ws.receive()
                    if raw.get("bytes") is not None:
                        seen_audio = True
                        continue
                    ev = json.loads(raw["text"])
                    if ev["type"] == "speech.metrics":
                        seen_metrics = True
                    elif ev["type"] == "transcript.final" and ev.get("speaker") == "agent":
                        seen_agent_final = True
                    elif ev["type"] == "session.state" and ev.get("state") == "active_listening":
                        if seen_agent_final:
                            break

                assert seen_metrics
                assert seen_audio
                assert seen_agent_final

                ws.send_json({"type": "session.end", "ctrl_seq": 2, "last_audio_seq": 40})
                assert ws.receive_json()["state"] == "ended"

        assert isinstance(bundle.llm, FakeLLM)
        assert len(bundle.llm.calls) == 1
        record = store.get_session(sid)
        assert record is not None
        assert record["turns"] == 2
        assert record.get("speech_eval_delivered") is True
        assert record["transcript"][0]["speaker"] == "user"
        assert record["transcript"][0]["text"] == "Night buses keep cities moving."

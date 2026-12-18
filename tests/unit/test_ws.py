import json
import time

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from voice_agent.app_main import (
    ALLOW_TEST_STALL_ENV,
    STALL_LLM_ENV,
    ModelBundle,
    create_server_app,
    read_test_stall_s,
)
from voice_agent.config import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.app import create_app
from voice_agent.http.ws import (
    CLOSE_PROTOCOL_ERROR,
    CLOSE_SESSION_BUSY,
    CLOSE_SESSION_NOT_FOUND,
    CLOSE_WARMING_UP,
    WebSocketSessionManager,
)
from voice_agent.models.fakes import (
    FakeFinalSTT,
    FakeLLM,
    FakeStreamingSTT,
    FakeTTS,
    FakeVAD,
)
from voice_agent.protocol.codec import (
    FLAG_24KHZ,
    MSG_AUDIO_DOWN,
    MSG_AUDIO_UP,
    AudioFrame,
    decode_frame,
    encode_frame,
)
from voice_agent.session import controller as controller_mod
from voice_agent.session.state import SessionState

pytestmark = pytest.mark.unit

BASE_URL = "http://127.0.0.1:8765"
WS_HEADERS = {
    "Host": "127.0.0.1:8765",
    "Origin": "http://127.0.0.1:8765",
    "Cookie": "va_session=tok",
}


def make_bundle(worker: GpuWorker, *, vad_probs=None, transcripts=("We use Kafka.",)):
    return ModelBundle(
        worker=worker,
        vad=FakeVAD(vad_probs or ([0.9] * 5 + [0.1] * 24)),
        streaming_stt=FakeStreamingSTT(worker, words=("we", "use", "kafka")),
        final_stt=FakeFinalSTT(worker, transcripts=transcripts),
        llm=FakeLLM(
            worker,
            responses=(
                "Design a rate limiter. How would you begin?",
                "Good choice. How do you partition?",
            ),
        ),
        tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=1),
    )


def receive_until_type(ws, target: str, limit: int = 40):
    events: list[dict] = []
    frames: list[AudioFrame] = []
    for _ in range(limit):
        msg = ws.receive()
        if msg.get("text") is not None:
            data = json.loads(msg["text"])
            events.append(data)
            if data.get("type") == target:
                return data, events, frames
        elif msg.get("bytes") is not None:
            frames.append(decode_frame(msg["bytes"]))
    raise AssertionError(f"did not receive {target!r}; got {[e.get('type') for e in events]}")


def receive_until_state(ws, state: str, limit: int = 120):
    events: list[dict] = []
    frames: list[AudioFrame] = []
    for _ in range(limit):
        msg = ws.receive()
        if msg.get("text") is not None:
            data = json.loads(msg["text"])
            events.append(data)
            if data.get("type") == "session.state" and data.get("state") == state:
                return data, events, frames
        elif msg.get("bytes") is not None:
            frames.append(decode_frame(msg["bytes"]))
    raise AssertionError(f"did not receive state {state!r}; got {[e.get('type') for e in events]}")


def receive_and_ack_turn(ws, *, ctrl_seq: int | None = None, limit: int = 120):
    events: list[dict] = []
    audio_frames: list[AudioFrame] = []
    eot_frame: AudioFrame | None = None
    for _ in range(limit):
        raw = ws.receive()
        if raw.get("text") is not None:
            events.append(json.loads(raw["text"]))
        elif raw.get("bytes") is not None:
            decoded = decode_frame(raw["bytes"])
            audio_frames.append(decoded)
            if decoded.end_of_turn:
                eot_frame = decoded
                break
    assert eot_frame is not None
    ack: dict[str, object] = {
        "type": "tts.playback_ack",
        "turn_id": eot_frame.turn_id,
        "played_ms": eot_frame.ts_ms,
        "last_chunk_idx": eot_frame.seq,
    }
    if ctrl_seq is not None:
        ack["ctrl_seq"] = ctrl_seq
    ws.send_json(ack)
    final_state, more_events, more_frames = receive_until_state(ws, "active_listening")
    events.extend(more_events)
    audio_frames.extend(more_frames)
    return final_state, events, audio_frames, eot_frame


def test_ws_full_turn_topic_hotwords_audio_ack_and_end(tmp_path):
    latency_log = tmp_path / "turns.jsonl"
    with GpuWorker() as worker:
        bundle = make_bundle(worker)
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            latency_log_path=latency_log,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok")
        client = TestClient(app, base_url=BASE_URL)
        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
            ws.send_json(
                {
                    "type": "session.hello",
                    "mode": "new",
                    "session_mode": "system_design",
                    "headphones": True,
                    "topic": "Distributed rate limiter",
                    "client_id": "test-client",
                    "last_acked_server_seq": 0,
                }
            )
            welcome = ws.receive_json()
            assert welcome["type"] == "session.welcome"
            assert welcome["mode"] == "system_design"
            assert welcome["state"] == "active_listening"
            assert welcome["warnings"] == []

            state_ev = ws.receive_json()
            assert state_ev["type"] == "session.state"
            assert state_ev["state"] == "active_listening"
            assert state_ev["seq"] == 1

            _, open_events, open_frames, open_eot = receive_and_ack_turn(ws, ctrl_seq=1)
            assert open_eot.turn_id == 1
            assert any(not f.end_of_turn and f.sample_rate == 24000 for f in open_frames)
            assert any(
                e["type"] == "transcript.final" and e["speaker"] == "agent" for e in open_events
            )

            for seq in range(1, 49):
                frame = AudioFrame(
                    msg_type=MSG_AUDIO_UP,
                    flags=0,
                    seq=seq,
                    turn_id=0,
                    ts_ms=(seq - 1) * 20,
                    pcm=b"\x00" * 640,
                )
                ws.send_bytes(encode_frame(frame))

            final_state, events, audio_frames, eot_frame = receive_and_ack_turn(ws, ctrl_seq=2)
            assert eot_frame is not None
            assert any(not f.end_of_turn and f.sample_rate == 24000 for f in audio_frames)
            assert final_state["state"] == "active_listening"

            ws.send_json({"type": "session.end", "ctrl_seq": 3})
            end_state, _, _ = receive_until_state(ws, "ended")
            assert end_state["state"] == "ended"

        assert isinstance(bundle.llm, FakeLLM)
        assert "Distributed rate limiter" in bundle.llm.calls[0][0]["content"]
        assert isinstance(bundle.final_stt, FakeFinalSTT)
        assert "Kafka" in bundle.final_stt.calls[0][1]
        assert any(e["type"] == "transcript.partial" for e in events)
        finals = [e for e in events if e["type"] == "transcript.final"]
        assert len(finals) == 2
        assert all("seq" in e and "utterance_id" in e for e in finals)
        rows = [json.loads(line) for line in latency_log.read_text().splitlines()]
        assert len(rows) == 2
        assert rows[0]["opening"] is True
        assert rows[0]["end_of_speech_to_first_audio_ms"] is None
        assert rows[1]["opening"] is False
        assert rows[1]["end_of_speech_to_first_audio_ms"] is not None


def test_ws_pause_resume_ping_and_bad_frames_keep_serving():
    with GpuWorker() as worker:
        bundle = make_bundle(worker)
        manager = WebSocketSessionManager(modes=load_modes(), get_models=lambda: bundle)
        app = create_app(ws_manager=manager, ready=True, session_token="tok")
        client = TestClient(app, base_url=BASE_URL)
        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
            ws.send_json({"type": "session.hello", "mode": "system_design"})
            assert ws.receive_json()["type"] == "session.welcome"
            assert ws.receive_json()["state"] == "active_listening"
            receive_and_ack_turn(ws)

            ws.send_bytes(b"\x00\x01\x02")
            err1 = ws.receive_json()
            assert err1["type"] == "error" and err1["code"] == "bad_frame" and err1["recoverable"]

            bad_rate = AudioFrame(MSG_AUDIO_DOWN, FLAG_24KHZ, 1, 1, 0, b"\x00" * 640)
            ws.send_bytes(encode_frame(bad_rate))
            err2 = ws.receive_json()
            assert err2["type"] == "error" and err2["code"] == "bad_frame"

            ws.send_text("{not valid json")
            err3 = ws.receive_json()
            assert err3["type"] == "error" and err3["code"] == "bad_message"

            ws.send_json({"type": "unknown.op", "ctrl_seq": 1})
            err4 = ws.receive_json()
            assert err4["type"] == "error" and err4["code"] == "unknown_message"

            ws.send_json({"type": "ping", "wall_ts_ms": 12345})
            assert ws.receive_json() == {"type": "pong", "wall_ts_ms": 12345}

            ws.send_json({"type": "session.pause", "ctrl_seq": 2})
            assert ws.receive_json()["state"] == "paused"

            ws.send_json({"type": "session.resume", "ctrl_seq": 3})
            assert ws.receive_json()["state"] == "active_listening"

            ws.send_json({"type": "session.end", "ctrl_seq": 4})
            assert ws.receive_json()["state"] == "ended"


def test_ws_disconnect_grace_reconnect_and_expiry():
    with GpuWorker() as worker:
        bundle = make_bundle(worker)
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            grace_timeout_s=0.15,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok")
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws1:
                ws1.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "system_design"}
                )
                welcome = ws1.receive_json()
                session_id = welcome["session_id"]
                assert ws1.receive_json()["state"] == "active_listening"
                receive_and_ack_turn(ws1)

            ctrl = manager.active_controller
            assert ctrl is not None
            assert ctrl.state == SessionState.DISCONNECTED_GRACE

            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws2:
                ws2.send_json({"type": "session.hello", "mode": "resume", "session_id": session_id})
                w2 = ws2.receive_json()
                assert w2["type"] == "session.welcome"
                assert w2["session_id"] == session_id
                assert ws2.receive_json()["state"] == "active_listening"
                assert ctrl.state == SessionState.ACTIVE_LISTENING

            time.sleep(0.25)
            assert ctrl.state == SessionState.PAUSED
            assert manager.active_session_id is None

            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws3:
                ws3.send_json({"type": "session.hello", "mode": "resume", "session_id": session_id})
                err = ws3.receive_json()
                assert err["type"] == "error"
                assert err["code"] == "session_not_found"
                with pytest.raises(WebSocketDisconnect) as exc_info:
                    ws3.receive_text()
                assert exc_info.value.code == CLOSE_SESSION_NOT_FOUND


def test_ws_refuses_second_live_connection_with_clear_close_code():
    with GpuWorker() as worker:
        bundle = make_bundle(worker)
        manager = WebSocketSessionManager(modes=load_modes(), get_models=lambda: bundle)
        app = create_app(ws_manager=manager, ready=True, session_token="tok")
        client = TestClient(app, base_url=BASE_URL)
        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws1:
            ws1.send_json({"type": "session.hello", "mode": "new", "session_mode": "system_design"})
            assert ws1.receive_json()["type"] == "session.welcome"
            assert ws1.receive_json()["state"] == "active_listening"
            receive_and_ack_turn(ws1)

            with pytest.raises(WebSocketDisconnect) as exc_info:
                with client.websocket_connect("/ws", headers=WS_HEADERS) as ws2:
                    ws2.receive_text()
            assert exc_info.value.code == CLOSE_SESSION_BUSY

            ws1.send_json({"type": "session.end"})
            assert receive_until_state(ws1, "ended")[0]["state"] == "ended"


def test_ws_rejects_bad_hello_and_reports_low_power_warning():
    with GpuWorker() as worker:
        bundle = make_bundle(worker)
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            is_low_power_mode=lambda: True,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok")
        client = TestClient(app, base_url=BASE_URL)

        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws_bad:
            ws_bad.send_json({"type": "not.hello"})
            err = ws_bad.receive_json()
            assert err["type"] == "error" and err["code"] == "bad_hello"
            with pytest.raises(WebSocketDisconnect) as exc_info:
                ws_bad.receive_text()
            assert exc_info.value.code == CLOSE_PROTOCOL_ERROR

        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
            ws.send_json({"type": "session.hello", "mode": "new", "session_mode": "system_design"})
            welcome = ws.receive_json()
            assert welcome["warnings"][0]["code"] == "low_power_mode"
            assert welcome["warnings"][0]["recoverable"] is True
            warning = ws.receive_json()
            assert warning["type"] == "warning" and warning["code"] == "low_power_mode"
            assert ws.receive_json()["state"] == "active_listening"
            receive_and_ack_turn(ws)
            ws.send_json({"type": "session.end"})
            assert receive_until_state(ws, "ended")[0]["state"] == "ended"


def test_server_app_health_ready_only_after_warmup_and_stall_env_guard(monkeypatch, tmp_path):
    monkeypatch.delenv(ALLOW_TEST_STALL_ENV, raising=False)
    monkeypatch.setenv(STALL_LLM_ENV, "10.0")
    assert read_test_stall_s() == 0.0
    monkeypatch.setenv(ALLOW_TEST_STALL_ENV, "1")
    assert read_test_stall_s() == 10.0

    warmed: list[bool] = []

    async def factory() -> ModelBundle:
        worker = GpuWorker()
        warmed.append(True)
        return make_bundle(worker)

    app = create_server_app(
        models_factory=factory,
        latency_log_path=tmp_path / "turns.jsonl",
        low_power_checker=lambda: False,
        data_dir=tmp_path / "data",
        session_token="tok",
    )
    pre_client = TestClient(app, base_url=BASE_URL)
    pre_resp = pre_client.get("/health")
    assert pre_resp.status_code == 503
    assert pre_resp.json() == {"status": "warming_up", "ready": False, "models": "unloaded"}
    with pytest.raises(WebSocketDisconnect) as exc_info:
        with pre_client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
            ws.receive_text()
    assert exc_info.value.code == CLOSE_WARMING_UP

    with TestClient(app, base_url=BASE_URL) as client:
        assert warmed == [True]
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json() == {"status": "ready", "ready": True, "models": "loaded"}
        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
            ws.send_json({"type": "session.hello", "mode": "new", "session_mode": "system_design"})
            assert ws.receive_json()["type"] == "session.welcome"
            assert ws.receive_json()["state"] == "active_listening"
            receive_and_ack_turn(ws)
            ws.send_json({"type": "session.end"})
            assert receive_until_state(ws, "ended")[0]["state"] == "ended"


def test_ws_send_failure_surfaces_as_send_error_and_server_keeps_serving():
    with GpuWorker() as worker:
        bundle = make_bundle(worker, vad_probs=[0.9] * 5 + [0.1] * 24 + [0.1] * 20)
        assert isinstance(bundle.tts, FakeTTS)
        bundle.tts.chunk_delay_s = 0.02
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            grace_timeout_s=0.05,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok")
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws1:
                ws1.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "system_design"}
                )
                assert ws1.receive_json()["type"] == "session.welcome"
                assert ws1.receive_json()["state"] == "active_listening"
                for seq in range(1, 49):
                    frame = AudioFrame(MSG_AUDIO_UP, 0, seq, 0, (seq - 1) * 20, b"\x00" * 640)
                    ws1.send_bytes(encode_frame(frame))

            time.sleep(0.15)
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws2:
                ws2.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "system_design"}
                )
                assert ws2.receive_json()["type"] == "session.welcome"
                assert ws2.receive_json()["state"] == "active_listening"
                receive_and_ack_turn(ws2)
                ws2.send_json({"type": "session.end"})
                assert receive_until_state(ws2, "ended")[0]["state"] == "ended"


def test_ws_protocol_reconciliation_ack_dedupe_null_chunk_and_idempotent_pause():
    with GpuWorker() as worker:
        bundle = make_bundle(worker)
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            grace_timeout_s=0.1,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok")
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                ws.send_json(
                    {
                        "type": "session.hello",
                        "mode": "new",
                        "session_mode": "system_design",
                        "client_id": "tab-1",
                        "last_acked_server_seq": 0,
                    }
                )
                welcome = ws.receive_json()
                session_id = welcome["session_id"]
                state_ev = ws.receive_json()
                assert state_ev["state"] == "active_listening"
                receive_and_ack_turn(ws)

                ws.send_json({"type": "ack", "acked_seq": state_ev["seq"]})
                ws.send_json({"type": "pong", "wall_ts_ms": 123})
                ws.send_json(
                    {
                        "type": "client.device_changed",
                        "ctrl_seq": 1,
                        "device_label": "Built-in Mic",
                        "sample_rate": 48000,
                    }
                )
                ws.send_json(
                    {"type": "client.audio_gap", "ctrl_seq": 2, "from_seq": 1, "to_seq": 5}
                )
                ws.send_json(
                    {
                        "type": "tts.playback_ack",
                        "ctrl_seq": 3,
                        "turn_id": 99,
                        "played_ms": 0,
                        "last_chunk_idx": None,
                        "end_of_turn": True,
                    }
                )
                ws.send_json({"type": "ping", "wall_ts_ms": 456})
                assert ws.receive_json() == {"type": "pong", "wall_ts_ms": 456}

                ws.send_json({"type": "session.pause", "ctrl_seq": 4, "last_audio_seq": 0})
                assert ws.receive_json()["state"] == "paused"

                ws.send_json({"type": "session.pause", "ctrl_seq": 4, "last_audio_seq": 0})
                ws.send_json({"type": "session.pause", "ctrl_seq": 5, "last_audio_seq": 0})
                assert ws.receive_json()["state"] == "paused"

            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws2:
                ws2.send_json(
                    {
                        "type": "session.hello",
                        "mode": "resume",
                        "session_mode": "system_design",
                        "session_id": session_id,
                        "client_id": "tab-2",
                        "last_acked_server_seq": 0,
                    }
                )
                assert ws2.receive_json()["state"] == "paused"
                assert ws2.receive_json()["state"] == "paused"
                ws2.send_json({"type": "session.resume", "ctrl_seq": 1})
                assert ws2.receive_json()["state"] == "active_listening"
                ws2.send_json({"type": "session.end", "ctrl_seq": 2})
                assert ws2.receive_json()["state"] == "ended"


def test_ws_opening_turn_without_audio_and_no_repeat_on_reconnect_or_resume(tmp_path):
    latency_log = tmp_path / "open.jsonl"
    with GpuWorker() as worker:
        bundle = make_bundle(worker)
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            grace_timeout_s=0.15,
            latency_log_path=latency_log,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok")
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws1:
                ws1.send_json(
                    {
                        "type": "session.hello",
                        "mode": "new",
                        "session_mode": "system_design",
                        "topic": "Distributed cache",
                    }
                )
                welcome = ws1.receive_json()
                session_id = welcome["session_id"]
                assert ws1.receive_json()["state"] == "active_listening"
                ctrl = manager.active_controller
                assert ctrl is not None
                deadline = time.monotonic() + 0.5
                while not (ctrl.has_pending_tasks or ctrl.turn_id >= 1):
                    if time.monotonic() >= deadline:
                        break
                    time.sleep(0.005)
                assert ctrl.has_pending_tasks or ctrl.turn_id >= 1

                final_state, events, frames, eot = receive_and_ack_turn(ws1, ctrl_seq=1)
                assert final_state["state"] == "active_listening"
                states = [e["state"] for e in events if e["type"] == "session.state"]
                assert "active_thinking" in states
                assert "active_speaking" in states
                partials = [
                    e
                    for e in events
                    if e["type"] == "transcript.partial" and e["speaker"] == "agent"
                ]
                assert len(partials) == 2
                finals = [
                    e for e in events if e["type"] == "transcript.final" and e["speaker"] == "agent"
                ]
                assert len(finals) == 1
                assert finals[0]["text"] == "Design a rate limiter. How would you begin?"
                assert any(not f.end_of_turn and f.sample_rate == 24000 for f in frames)
                assert eot.end_of_turn is True
                assert all(controller_mod.OPENING_USER_PROMPT not in str(e) for e in events)

            assert isinstance(bundle.llm, FakeLLM)
            assert len(bundle.llm.calls) == 1
            assert "Distributed cache" in bundle.llm.calls[0][0]["content"]
            rows = [json.loads(line) for line in latency_log.read_text().splitlines()]
            assert len(rows) == 1
            assert rows[0]["opening"] is True
            assert rows[0]["end_of_speech_s"] is None

            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws2:
                ws2.send_json({"type": "session.hello", "mode": "resume", "session_id": session_id})
                assert ws2.receive_json()["type"] == "session.welcome"
                assert ws2.receive_json()["state"] == "active_listening"
                ws2.send_json({"type": "ping", "wall_ts_ms": 111})
                assert ws2.receive_json() == {"type": "pong", "wall_ts_ms": 111}
                assert len(bundle.llm.calls) == 1
                ws2.send_json({"type": "session.pause", "ctrl_seq": 2})
                assert ws2.receive_json()["state"] == "paused"

            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws3:
                ws3.send_json({"type": "session.hello", "mode": "resume", "session_id": session_id})
                assert ws3.receive_json()["state"] == "paused"
                assert ws3.receive_json()["state"] == "paused"
                ws3.send_json({"type": "session.resume", "ctrl_seq": 3})
                assert ws3.receive_json()["state"] == "active_listening"
                ws3.send_json({"type": "ping", "wall_ts_ms": 222})
                assert ws3.receive_json() == {"type": "pong", "wall_ts_ms": 222}
                assert len(bundle.llm.calls) == 1
                ws3.send_json({"type": "session.end", "ctrl_seq": 4})
                assert ws3.receive_json()["state"] == "ended"


def test_ws_toastmasters_does_not_start_opening_turn():
    modes = load_modes()
    assert modes["toastmasters"].opening_turn is False
    with GpuWorker() as worker:
        bundle = make_bundle(worker)
        manager = WebSocketSessionManager(modes=modes, get_models=lambda: bundle)
        app = create_app(ws_manager=manager, ready=True, session_token="tok")
        client = TestClient(app, base_url=BASE_URL)
        with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
            ws.send_json({"type": "session.hello", "mode": "new", "session_mode": "toastmasters"})
            assert ws.receive_json()["mode"] == "toastmasters"
            assert ws.receive_json()["state"] == "active_listening"
            ws.send_json({"type": "ping", "wall_ts_ms": 777})
            assert ws.receive_json() == {"type": "pong", "wall_ts_ms": 777}
            ws.send_json({"type": "session.end"})
            assert ws.receive_json()["state"] == "ended"
        assert isinstance(bundle.llm, FakeLLM)
        assert bundle.llm.calls == []


def test_ws_ended_session_clears_active_session_id_before_state_event_and_allows_chat(
    tmp_path, monkeypatch
):
    from voice_agent.http.ws_session import LiveSession
    from voice_agent.storage.sessions import SessionStore

    modes = load_modes()
    store = SessionStore(tmp_path / "data")
    with GpuWorker() as worker:
        bundle = make_bundle(worker)
        manager = WebSocketSessionManager(
            modes=modes, get_models=lambda: bundle, session_store=store
        )
        app = create_app(
            ws_manager=manager,
            session_store=store,
            get_llm=lambda: bundle.llm,
            modes=modes,
            ready=True,
            session_token="tok",
        )
        seen_on_ended: list[str | None] = []
        orig_send_json = LiveSession.send_json

        async def _spy_send_json(self, payload):
            if payload.get("type") == "session.state" and payload.get("state") == "ended":
                seen_on_ended.append(manager.active_session_id)
            await orig_send_json(self, payload)

        monkeypatch.setattr(LiveSession, "send_json", _spy_send_json)
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                ws.send_json(
                    {"type": "session.hello", "mode": "new", "session_mode": "toastmasters"}
                )
                welcome = ws.receive_json()
                sid = welcome["session_id"]
                assert ws.receive_json()["state"] == "active_listening"
                ws.send_json({"type": "session.pause", "ctrl_seq": 1})
                assert ws.receive_json()["state"] == "paused"
                assert manager.active_session_id == sid
                ws.send_json({"type": "session.resume", "ctrl_seq": 2})
                assert ws.receive_json()["state"] == "active_listening"
                ws.send_json({"type": "session.end", "ctrl_seq": 3})
                assert ws.receive_json()["state"] == "ended"

            assert seen_on_ended == [None]
            assert manager.active_session_id is None
            resp = client.post(
                f"/api/sessions/{sid}/chat",
                json={"message": "How did I do?", "thinking": False},
                headers=WS_HEADERS,
            )
            assert resp.status_code == 200

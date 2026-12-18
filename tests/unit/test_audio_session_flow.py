import json
import time
import wave
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from tests.unit.test_ws import WS_HEADERS, make_bundle, receive_and_ack_turn, receive_until_state
from voice_agent.audio import session_audio
from voice_agent.audio.layout import read_index
from voice_agent.config import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.app import create_app
from voice_agent.http.ws import WebSocketSessionManager
from voice_agent.protocol.codec import MSG_AUDIO_UP, AudioFrame, encode_frame
from voice_agent.storage import SessionStore

pytestmark = pytest.mark.unit

BASE_URL = "http://127.0.0.1:8765"


def _speech_frames(ws, first_seq: int, count: int, *, paced: bool = True) -> None:
    for seq in range(first_seq, first_seq + count):
        if paced:
            time.sleep(0.02)
        frame = AudioFrame(
            msg_type=MSG_AUDIO_UP,
            flags=0,
            seq=seq,
            turn_id=0,
            ts_ms=(seq - 1) * 20,
            pcm=b"\x10\x00" * 320,
        )
        ws.send_bytes(encode_frame(frame))


def _run_session(tmp_path, body, *, session_mode="toastmasters", vad_probs=None):
    store = SessionStore(tmp_path)
    with GpuWorker() as worker:
        bundle = make_bundle(worker, vad_probs=vad_probs or [0.05] * 400)
        manager = WebSocketSessionManager(
            modes=load_modes(), get_models=lambda: bundle, session_store=store
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                ws.send_json({"type": "session.hello", "mode": "new", "session_mode": session_mode})
                welcome = ws.receive_json()
                result = body(ws, welcome)
            sid = welcome["session_id"]
            deadline = time.monotonic() + 5
            while manager.active_session_id is not None and time.monotonic() < deadline:
                time.sleep(0.02)
    return store, sid, result


def test_pause_resume_rotate_user_segments_and_end_records_audio_block(tmp_path):
    def body(ws, welcome):
        assert ws.receive_json()["state"] == "active_listening"
        _speech_frames(ws, 1, 10)
        ws.send_json({"type": "session.pause", "ctrl_seq": 1})
        receive_until_state(ws, "paused")
        time.sleep(0.3)
        ws.send_json({"type": "session.resume", "ctrl_seq": 2})
        receive_until_state(ws, "active_listening")
        _speech_frames(ws, 11, 10)
        time.sleep(0.2)
        ws.send_json({"type": "session.end", "ctrl_seq": 3})
        receive_until_state(ws, "ended")

    store, sid, _ = _run_session(tmp_path, body)
    record = store.get_session(sid)
    assert record is not None
    assert record["audio_recording"] is True
    assert record["audio"]["recorded"] is True
    assert record["audio"]["compression"] == {"status": "pending"}
    assert record["audio"]["formats"] == ["wav"]
    index = read_index(store.sessions_dir / sid / "audio")
    users = [s for s in index["segments"] if s["stream"] == "user"]
    assert len(users) == 2 and all(s["closed"] for s in users)
    assert sum(s["samples"] for s in users) == 20 * 320
    first_end = users[0]["start_session_ms"] + users[0]["samples"] * 1000 // 16000
    assert users[1]["start_session_ms"] >= first_end
    assert users[1]["start_session_ms"] < first_end + 250
    assert record["audio"]["duration_ms"] >= first_end
    for seg in users:
        path = store.sessions_dir / sid / "audio" / f"user_{seg['segment']:04d}.wav"
        with wave.open(str(path), "rb") as fh:
            assert (fh.getframerate(), fh.getnframes()) == (16000, seg["samples"])


def test_agent_audio_sent_to_client_is_recorded_and_transcript_carries_audio_span(tmp_path):
    def body(ws, welcome):
        assert ws.receive_json()["state"] == "active_listening"
        _, events, frames, _ = receive_and_ack_turn(ws)
        ws.send_json({"type": "session.end", "ctrl_seq": 9})
        receive_until_state(ws, "ended")
        return events, frames

    store, sid, (events, frames) = _run_session(tmp_path, body, session_mode="system_design")
    sent_bytes = sum(len(f.pcm) for f in frames)
    assert sent_bytes > 0
    audio_dir = store.sessions_dir / sid / "audio"
    agents = [s for s in read_index(audio_dir)["segments"] if s["stream"] == "agent"]
    assert sum(s["samples"] for s in agents) * 2 == sent_bytes
    assert agents[0]["rate"] == 24000 and agents[0]["turn_id"] == frames[0].turn_id
    record = store.get_session(sid)
    assert record is not None
    entry = next(t for t in record["transcript"] if t["speaker"] == "agent")
    assert entry["audio_start_ms"] == agents[0]["start_session_ms"]
    expected_end = agents[-1]["start_session_ms"] + agents[-1]["samples"] * 1000 // 24000
    assert entry["audio_end_ms"] == expected_end
    final = next(e for e in events if e.get("type") == "transcript.final")
    assert final["audio_start_ms"] == entry["audio_start_ms"]
    json.dumps(record)


def test_low_disk_session_runs_without_audio_and_records_the_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(session_audio.shutil, "disk_usage", lambda path: SimpleNamespace(free=1024))

    def body(ws, welcome):
        assert ws.receive_json()["code"] == "audio_disabled"
        assert ws.receive_json()["state"] == "active_listening"
        _speech_frames(ws, 1, 10, paced=False)
        time.sleep(0.1)
        ws.send_json({"type": "session.end", "ctrl_seq": 1})
        events = receive_until_state(ws, "ended")[1]
        return welcome, events

    store, sid, (welcome, events) = _run_session(tmp_path, body)
    record = store.get_session(sid)
    assert record is not None
    assert record["status"] == "ended"
    assert record["audio_recording"] is False
    assert record["audio"]["recorded"] is False
    assert record["audio"]["formats"] == []
    assert not (store.sessions_dir / sid / "audio").exists()
    assert [w["code"] for w in welcome["warnings"]] == ["audio_disabled"]
    assert not [e for e in events if e.get("type") == "warning"]

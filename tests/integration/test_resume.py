import contextlib
import json
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tests.integration.test_ws import (
    BASE_URL,
    WS_HEADERS,
    make_bundle,
    receive_and_ack_turn,
    receive_until_state,
)
from voice_agent.app_main import ModelBundle, create_server_app
from voice_agent.audio.layout import read_index, wav_files
from voice_agent.audio.session_audio import SessionAudioWriter
from voice_agent.config import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http import ws_resume
from voice_agent.http.app import create_app
from voice_agent.http.ws import (
    CLOSE_SESSION_BUSY,
    CLOSE_SESSION_NOT_FOUND,
    WebSocketSessionManager,
)
from voice_agent.models.fakes import FakeFinalSTT, FakeLLM, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.protocol.codec import MSG_AUDIO_UP, AudioFrame, encode_frame
from voice_agent.session.conversation import Conversation
from voice_agent.session.rehydrate import history_start_for_cap, restored_elapsed_ms
from voice_agent.session.turn_context import OPENING_USER_PROMPT as OPENING
from voice_agent.storage import SessionStore

SGOOD = "20261210T080000Z-aaa111"
ORIGIN = {"Origin": BASE_URL, "Cookie": "va_session=tok"}


def speak(ws, count: int = 29, *, first_seq: int = 1, size: int = 1024) -> None:
    for seq in range(first_seq, first_seq + count):
        frame = AudioFrame(
            msg_type=MSG_AUDIO_UP,
            flags=0,
            seq=seq,
            turn_id=0,
            ts_ms=(seq - 1) * 20,
            pcm=b"\x10\x00" * (size // 2),
        )
        ws.send_bytes(encode_frame(frame))


def render(messages: list[dict[str, str]]) -> str:
    return "".join(f"{m['role']}: {m['content']}\n" for m in messages)


def transcript_messages(record: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "user" if t["speaker"] == "user" else "assistant", "content": t["text"]}
        for t in record["transcript"]
        if t["text"]
    ]


def status_of(store: SessionStore, sid: str) -> str | None:
    record = store.get_session(sid)
    return None if record is None else record["status"]


def wait_for(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met in time")


def receive_json_until(ws, predicate, limit: int = 200) -> tuple[dict[str, Any], list[dict]]:
    seen: list[dict] = []
    for _ in range(limit):
        msg = ws.receive()
        if msg.get("text") is None:
            continue
        data = json.loads(msg["text"])
        seen.append(data)
        if predicate(data):
            return data, seen
    raise AssertionError(f"not found in {[m.get('type') for m in seen]}")


def is_restoring(status: str):
    return lambda m: m.get("type") == "session.restoring" and m.get("status") == status


def chat_bundle(worker: GpuWorker) -> ModelBundle:
    return make_bundle(worker, vad_probs=([0.9] * 5 + [0.1] * 24) * 6)


@contextlib.contextmanager
def live_app(
    data_dir: Path,
    *,
    grace_s: float = 0.1,
    bundle_fn=chat_bundle,
    recover: bool = False,
) -> Iterator[tuple[TestClient, WebSocketSessionManager, ModelBundle, SessionStore]]:
    store = SessionStore(data_dir)
    if recover:
        store.recover_stale()
    with GpuWorker() as worker:
        bundle = bundle_fn(worker)
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            grace_timeout_s=grace_s,
            session_store=store,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with TestClient(app, base_url=BASE_URL) as client:
            client.get("/")
            yield client, manager, bundle, store


@contextlib.contextmanager
def session_ws(client, session_mode: str = "system_design", **extra: Any):
    with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
        ws.send_json(
            {"type": "session.hello", "mode": "new", "session_mode": session_mode, **extra}
        )
        sid = ws.receive_json()["session_id"]
        assert ws.receive_json()["state"] == "active_listening"
        yield ws, sid


def play_conversation(client, **extra: Any) -> str:
    with session_ws(client, persona="strict", topic="Distributed cache", **extra) as (ws, sid):
        receive_and_ack_turn(ws, ctrl_seq=1)
        speak(ws)
        receive_and_ack_turn(ws, ctrl_seq=2)
    return sid


def wait_released(manager: WebSocketSessionManager, store: SessionStore, sid: str) -> None:
    def done() -> bool:
        record = store.get_session(sid)
        return (
            manager.active_session_id is None
            and record is not None
            and (record["status"] != "in_progress")
        )

    wait_for(done)


@contextlib.contextmanager
def hello_resume(client, sid: str):
    with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
        ws.send_json({"type": "session.hello", "mode": "resume", "session_id": sid})
        yield ws


def assert_rehydrated(bundle: ModelBundle, before: dict[str, Any], calls_before: int) -> None:
    assert isinstance(bundle.llm, FakeLLM)
    system = bundle.llm.calls[0][0]
    history = transcript_messages(before)
    assert "".join(bundle.llm.kv_state) == render([system, *history])
    assert len(bundle.llm.calls) == calls_before


def test_resume_after_grace_expiry_restores_everything_and_continues(tmp_path):
    with live_app(tmp_path) as (client, manager, bundle, store):
        sid = play_conversation(client)
        wait_released(manager, store, sid)
        before = store.get_session(sid)
        assert before is not None
        assert before["status"] == "paused" and before["resumable"] is True
        assert before["audio"]["compression"] == {"status": "none"}
        assert len(before["transcript"]) == 3
        index_before = read_index(store.sessions_dir / sid / "audio")["segments"]
        assert isinstance(bundle.llm, FakeLLM)
        calls_before = len(bundle.llm.calls)
        original_system = bundle.llm.calls[0][0]["content"]
        assert "Distributed cache" in original_system

        with hello_resume(client, sid) as ws:
            welcome = ws.receive_json()
            assert welcome["type"] == "session.welcome"
            assert welcome["session_id"] == sid and welcome["restoring"] is True
            assert welcome["persona"] == "strict"
            assert welcome["session_ms"] >= before["active_duration_ms"]
            restoring = ws.receive_json()
            assert restoring["type"] == "session.restoring"
            assert restoring["status"] == "restoring" and restoring["turns"] == 3
            receive_json_until(ws, is_restoring("ready"))
            assert_rehydrated(bundle, before, calls_before)
            assert status_of(store, sid) == "in_progress"

            speak(ws)
            _, events, _, _ = receive_and_ack_turn(ws, ctrl_seq=1)
            assert not [e for e in events if e.get("type") == "timer.signal"]
            finals = [e for e in events if e.get("type") == "transcript.final"]
            assert [f["speaker"] for f in finals] == ["user", "agent"]
            ws.send_json({"type": "session.end", "ctrl_seq": 2})
            receive_until_state(ws, "ended")

        new_call = bundle.llm.calls[-1]
        assert len(bundle.llm.calls) == calls_before + 1
        assert new_call[0]["content"] == original_system
        assert new_call[:-1] == [bundle.llm.calls[0][0], *transcript_messages(before)]
        assert new_call[-1] == {"role": "user", "content": "We use Kafka."}
        assert all("Begin the interview now" not in m["content"] for m in new_call)

        after = store.get_session(sid)
        assert after is not None and after["status"] == "ended"
        assert after["id"] == sid and after["persona"] == "strict"
        assert after["transcript"][: len(before["transcript"])] == before["transcript"]
        at_ms = [t["at_ms"] for t in after["transcript"]]
        assert at_ms == sorted(at_ms)
        turn_ids = [t["turn_id"] for t in after["transcript"]]
        assert turn_ids == sorted(turn_ids) and turn_ids[-1] > turn_ids[2]
        old_max = max(s["segment"] for s in index_before)
        index_after = read_index(store.sessions_dir / sid / "audio")["segments"]
        assert [s["segment"] for s in index_after][: len(index_before)] == [
            s["segment"] for s in index_before
        ]
        new_segments = [s for s in index_after if s["segment"] > old_max]
        assert new_segments and all(
            s["start_session_ms"] >= before["active_duration_ms"] for s in new_segments
        )
        assert after["audio"]["compression"] == {"status": "pending"}


def test_resume_after_explicit_pause_survives_grace_expiry(tmp_path):
    with live_app(tmp_path) as (client, manager, bundle, store):
        with session_ws(client, persona="encouraging") as (ws, sid):
            receive_and_ack_turn(ws, ctrl_seq=1)
            ws.send_json({"type": "session.pause", "ctrl_seq": 2})
            receive_until_state(ws, "paused")
        wait_released(manager, store, sid)
        record = store.get_session(sid)
        assert record is not None and record["status"] == "paused" and record["resumable"]
        assert isinstance(bundle.llm, FakeLLM)
        calls_before = len(bundle.llm.calls)

        with hello_resume(client, sid) as ws2:
            assert ws2.receive_json()["type"] == "session.welcome"
            receive_json_until(ws2, is_restoring("ready"))
            assert_rehydrated(bundle, record, calls_before)
            ws2.send_json({"type": "session.end", "ctrl_seq": 1})
            receive_until_state(ws2, "ended")


def test_drill_can_repeat_a_topic_and_keeps_its_prompt_after_resume(tmp_path):
    drill = {"task": "Size the cache for peak load.", "success": "Shows sums.", "minutes": 10}
    config = {"allow_repeat": True, "drill": drill}
    with live_app(tmp_path) as (client, manager, bundle, store):
        assert isinstance(bundle.llm, FakeLLM)
        for _ in range(2):
            sid = play_conversation(client, mode_config=config)
            wait_released(manager, store, sid)
        assert drill["task"] in bundle.llm.calls[-1][0]["content"]
        with hello_resume(client, sid) as ws:
            receive_json_until(ws, is_restoring("ready"))
            speak(ws)
            receive_and_ack_turn(ws, ctrl_seq=1)
        assert drill["task"] in bundle.llm.calls[-1][0]["content"]
        record = store.get_session(sid)
        assert record is not None and record["mode_config"] == config


def test_in_memory_pause_resume_still_works_without_disk_rehydration(tmp_path):
    with live_app(tmp_path, grace_s=5.0) as (client, manager, bundle, store):
        with session_ws(client) as (ws, sid):
            receive_and_ack_turn(ws, ctrl_seq=1)
            ws.send_json({"type": "session.pause", "ctrl_seq": 2})
            receive_until_state(ws, "paused")
        controller = manager.active_controller
        assert controller is not None
        with hello_resume(client, sid) as ws2:
            welcome = ws2.receive_json()
            assert welcome["restoring"] is False
            assert manager.active_controller is controller
            ws2.send_json({"type": "session.end", "ctrl_seq": 10})
            receive_until_state(ws2, "ended")


def test_resume_after_server_restart_from_hard_killed_in_progress_session(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    with live_app(first) as (client, manager, bundle, store):
        with session_ws(client, persona="strict", topic="Rate limiter") as (ws, sid):
            receive_and_ack_turn(ws, ctrl_seq=1)
            speak(ws)
            receive_and_ack_turn(ws, ctrl_seq=2)
            time.sleep(0.3)
            live = store.get_session(sid)
            assert live is not None and live["status"] == "in_progress"
            shutil.copytree(first, second)
        assert isinstance(bundle.llm, FakeLLM)
        original_system = bundle.llm.calls[0][0]["content"]

    index_dir = second / "sessions" / sid / "audio"
    hard_killed = read_index(index_dir)
    assert hard_killed["segments"]
    with live_app(second, recover=True) as (client, manager, bundle, store):
        record = store.get_session(sid)
        assert record is not None
        assert record["status"] == "paused" and record["resumable"] is True
        assert record["audio"]["compression"] == {"status": "none"}
        assert record["audio"]["recorded"] is True and record["audio"]["duration_ms"] > 0
        assert len(record["transcript"]) == 3
        assert isinstance(bundle.llm, FakeLLM)

        with hello_resume(client, sid) as ws:
            welcome = ws.receive_json()
            assert welcome["session_id"] == sid and welcome["restoring"] is True
            assert welcome["session_ms"] >= record["active_duration_ms"]
            assert welcome["session_ms"] >= record["audio"]["duration_ms"] - 1
            receive_json_until(ws, is_restoring("ready"))
            assert bundle.llm.calls == []
            assert "".join(bundle.llm.kv_state) == render(
                [{"role": "system", "content": original_system}, *transcript_messages(record)]
            )
            speak(ws)
            receive_and_ack_turn(ws, ctrl_seq=1)
            ws.send_json({"type": "session.end", "ctrl_seq": 2})
            receive_until_state(ws, "ended")

        assert bundle.llm.calls[0][0]["content"] == original_system
        assert [m["content"] for m in bundle.llm.calls[0][1:-1]] == [
            m["content"] for m in transcript_messages(record)
        ]
        assert all(OPENING not in m["content"] for m in bundle.llm.calls[0])
        segments = read_index(index_dir)["segments"]
        old_max = max(s["segment"] for s in hard_killed["segments"])
        assert any(s["segment"] > old_max for s in segments)
        assert status_of(store, sid) == "ended"


def test_hello_resume_recovers_in_progress_record_even_without_startup_recovery(tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    with live_app(first) as (client, manager, bundle, store):
        with session_ws(client) as (ws, sid):
            receive_and_ack_turn(ws, ctrl_seq=1)
            time.sleep(0.2)
            shutil.copytree(first, second)
    with live_app(second, recover=False) as (client, manager, bundle, store):
        assert status_of(store, sid) == "in_progress"
        with hello_resume(client, sid) as ws:
            assert ws.receive_json()["type"] == "session.welcome"
            receive_json_until(ws, is_restoring("ready"))
            ws.send_json({"type": "session.end", "ctrl_seq": 1})
            receive_until_state(ws, "ended")


def test_user_speech_during_prefill_is_buffered_and_answered_after_ready(tmp_path):
    with live_app(tmp_path) as (client, manager, bundle, store):
        sid = play_conversation(client)
        wait_released(manager, store, sid)
        before = store.get_session(sid)
        assert before is not None and isinstance(bundle.llm, FakeLLM)
        bundle.llm.prefill_delay_s = 0.4
        with hello_resume(client, sid) as ws:
            receive_json_until(ws, is_restoring("restoring"))
            speak(ws)
            _, seen = receive_json_until(
                ws,
                lambda m: m.get("type") == "transcript.final" and m.get("speaker") == "agent",
            )
            types = [(m.get("type"), m.get("status"), m.get("speaker")) for m in seen]
            ready_at = types.index(("session.restoring", "ready", None))
            user_at = types.index(("transcript.final", "final", "user"))
            assert ready_at < user_at
            assert bundle.llm.calls[-1][-1] == {"role": "user", "content": "We use Kafka."}
            assert bundle.llm.calls[-1][1:-1] == transcript_messages(before)
            ws.send_json({"type": "session.end", "ctrl_seq": 9})
            receive_until_state(ws, "ended")


def test_prefill_failure_leaves_session_paused_with_recoverable_error_then_retry_works(tmp_path):
    with live_app(tmp_path) as (client, manager, bundle, store):
        sid = play_conversation(client)
        wait_released(manager, store, sid)
        assert isinstance(bundle.llm, FakeLLM)
        bundle.llm.fail_with = RuntimeError("kv exploded")
        with hello_resume(client, sid) as ws:
            _, seen = receive_json_until(ws, is_restoring("failed"))
            errors = [m for m in seen if m.get("type") == "error"]
            assert errors and errors[0]["code"] == "resume_failed" and errors[0]["recoverable"]
            assert [m["state"] for m in seen if m.get("type") == "session.state"][-1] == "paused"
            record = store.get_session(sid)
            assert record is not None and record["status"] == "paused"
            bundle.llm.fail_with = None
            ws.send_json({"type": "session.resume", "ctrl_seq": 1})
            receive_until_state(ws, "active_listening")
            speak(ws)
            receive_and_ack_turn(ws, ctrl_seq=2)
            assert bundle.llm.calls[-1][-1]["content"] == "We use Kafka."
            ws.send_json({"type": "session.end", "ctrl_seq": 3})
            receive_until_state(ws, "ended")


def test_ending_during_restore_cancels_prefill_and_leaves_no_pending_tasks(tmp_path):
    with live_app(tmp_path) as (client, manager, bundle, store):
        sid = play_conversation(client)
        wait_released(manager, store, sid)
        assert isinstance(bundle.llm, FakeLLM)
        bundle.llm.prefill_delay_s = 0.5
        with hello_resume(client, sid) as ws:
            receive_json_until(ws, is_restoring("restoring"))
            controller = manager.active_controller
            assert controller is not None
            ws.send_json({"type": "session.end", "ctrl_seq": 1})
            receive_until_state(ws, "ended")
        wait_for(lambda: manager.active_session_id is None)
        assert not controller.has_pending_tasks
        assert status_of(store, sid) == "ended"


def test_resume_refused_for_unknown_ended_and_abandoned_sessions(tmp_path):
    with live_app(tmp_path) as (client, manager, bundle, store):
        with session_ws(client) as (ws, ended_sid):
            receive_and_ack_turn(ws, ctrl_seq=1)
            ws.send_json({"type": "session.end", "ctrl_seq": 2})
            receive_until_state(ws, "ended")
        wait_for(lambda: manager.active_session_id is None)
        with session_ws(client, "toastmasters") as (_, empty_sid):
            pass
        wait_released(manager, store, empty_sid)
        assert status_of(store, empty_sid) == "abandoned"

        for sid in (ended_sid, empty_sid, "20261210T080000Z-zzz999", "not-an-id"):
            with hello_resume(client, sid) as probe:
                err = probe.receive_json()
                assert err["type"] == "error" and err["code"] == "session_not_found"
                with pytest.raises(WebSocketDisconnect) as exc:
                    probe.receive_text()
                assert exc.value.code == CLOSE_SESSION_NOT_FOUND
        assert manager.active_session_id is None
        assert status_of(store, ended_sid) == "ended"


def test_resume_refused_with_busy_code_while_another_session_is_attached(tmp_path):
    with live_app(tmp_path) as (client, manager, bundle, store):
        paused_sid = play_conversation(client)
        wait_released(manager, store, paused_sid)
        with session_ws(client) as (ws, live_sid):
            with hello_resume(client, paused_sid) as probe:
                with pytest.raises(WebSocketDisconnect) as exc:
                    probe.receive_text()
                assert exc.value.code == CLOSE_SESSION_BUSY
            assert manager.active_session_id == live_sid
            assert status_of(store, paused_sid) == "paused"


def test_starting_a_new_session_evicts_a_detached_one_to_paused_not_abandoned(tmp_path):
    with live_app(tmp_path, grace_s=30.0) as (client, manager, bundle, store):
        first_sid = play_conversation(client)
        assert manager.active_session_id == first_sid
        with session_ws(client) as (ws, second_sid):
            evicted = store.get_session(first_sid)
            assert evicted is not None
            assert evicted["status"] == "paused" and evicted["resumable"] is True
            ws.send_json({"type": "session.end", "ctrl_seq": 1})
            receive_until_state(ws, "ended")
        wait_for(lambda: manager.active_session_id is None)
        with hello_resume(client, first_sid) as ws2:
            assert ws2.receive_json()["session_id"] == first_sid
            receive_json_until(ws2, is_restoring("ready"))
            ws2.send_json({"type": "session.end", "ctrl_seq": 1})
            receive_until_state(ws2, "ended")


def test_server_shutdown_releases_attached_session_with_content_to_paused(tmp_path):
    data_dir = tmp_path / "data"

    async def factory() -> ModelBundle:
        return chat_bundle(GpuWorker())

    app = create_server_app(
        models_factory=factory,
        latency_log_path=tmp_path / "turns.jsonl",
        low_power_checker=lambda: False,
        session_token="tok",
        data_dir=data_dir,
    )
    with TestClient(app, base_url=BASE_URL) as client:
        client.get("/")
        with session_ws(client) as (ws, sid):
            receive_and_ack_turn(ws, ctrl_seq=1)
    record = SessionStore(data_dir).get_session(sid)
    assert record is not None
    assert record["status"] == "paused" and record["resumable"] is True


def test_rest_list_and_detail_expose_resumable_and_paused_is_deletable(tmp_path):
    with live_app(tmp_path) as (client, manager, bundle, store):
        sid = play_conversation(client)
        wait_released(manager, store, sid)
        listing = client.get("/api/sessions", headers=ORIGIN).json()
        row = next(item for item in listing if item["id"] == sid)
        assert row["status"] == "paused" and row["resumable"] is True
        detail = client.get(f"/api/sessions/{sid}", headers=ORIGIN).json()
        assert detail["resumable"] is True
        ended = client.delete(f"/api/sessions/{sid}", headers=ORIGIN)
        assert ended.status_code == 204


def paused_record(
    sid: str, *, mode: str = "system_design", turns=None, duration_ms: int = 0, **extra: Any
) -> dict[str, Any]:
    transcript = turns or [
        {
            "speaker": "agent",
            "text": "Design a cache.",
            "status": "final",
            "turn_id": 1,
            "played_ms": 900,
            "at_ms": 1000,
        },
        {
            "speaker": "user",
            "text": "I would use Redis.",
            "status": "final",
            "turn_id": 1,
            "played_ms": None,
            "at_ms": 5000,
        },
    ]
    return {
        "schema_version": 1,
        "id": sid,
        "mode": mode,
        "title": "Design a cache.",
        "topic": "",
        "started_at": "2026-12-10T08:00:00Z",
        "ended_at": None,
        "active_duration_ms": duration_ms,
        "status": "paused",
        "turns": len(transcript),
        "transcript": transcript,
        **extra,
    }


def test_restored_clock_past_wrap_up_does_not_repeat_wrap_up_signal(tmp_path):
    store = SessionStore(tmp_path)
    store.save_session(paused_record(SGOOD, duration_ms=3_400_000))
    with live_app(tmp_path) as (client, manager, bundle, _):
        with hello_resume(client, SGOOD) as ws:
            welcome = ws.receive_json()
            assert welcome["session_ms"] >= 3_400_000
            receive_json_until(ws, is_restoring("ready"))
            speak(ws)
            _, events, _, _ = receive_and_ack_turn(ws, ctrl_seq=1)
            assert not [e for e in events if e.get("type") == "timer.signal"]
            finals = [e for e in events if e.get("type") == "transcript.final"]
            assert finals[0]["session_start_ms"] >= 3_400_000
            ws.send_json({"type": "session.end", "ctrl_seq": 2})
            receive_until_state(ws, "ended")


def toastmasters_bundle(worker: GpuWorker, first_token_delay_s: float = 0.0) -> ModelBundle:
    return ModelBundle(
        worker=worker,
        vad=FakeVAD([0.9] * 6 + [0.05] * 40),
        streaming_stt=FakeStreamingSTT(worker),
        final_stt=FakeFinalSTT(
            worker, transcripts=("Uh good evening everyone you know we built a fast service.",)
        ),
        llm=FakeLLM(
            worker,
            responses=["Strong opening. Watch your fillers. Great closing."],
            first_token_delay_s=first_token_delay_s,
        ),
        tts=FakeTTS(worker, chunk_ms=20, chunks_per_word=2),
    )


def first_toastmasters_speech(client, *, finish: str | None) -> str:
    with session_ws(client, "toastmasters", persona="strict") as (ws, sid):
        speak(ws, 40)
        if finish is None:
            time.sleep(0.5)
            return sid
        ws.send_json({"type": "toastmasters.finish_speech", "ctrl_seq": 1})
        if finish == "delivered":
            from tests.unit.test_spoken_eval import _receive_eval_turn

            _receive_eval_turn(ws, ack=True)
            time.sleep(0.3)
        else:
            receive_json_until(
                ws,
                lambda m: m.get("type") == "session.state" and m.get("state") == "active_thinking",
            )
            ws.send_json({"type": "session.pause", "ctrl_seq": 2})
            stop, _ = receive_json_until(ws, lambda m: m.get("type") == "tts.stop")
            ws.send_json(
                {
                    "type": "tts.playback_ack",
                    "ctrl_seq": 3,
                    "turn_id": stop["turn_id"],
                    "played_ms": 0,
                }
            )
            receive_until_state(ws, "paused")
    return sid


def eval_calls(bundle: ModelBundle) -> list[list[dict[str, str]]]:
    assert isinstance(bundle.llm, FakeLLM)
    return [c for c in bundle.llm.calls if "Delivery metrics:" in c[-1]["content"]]


def test_toastmasters_resume_before_speech_finished_goes_straight_to_listening(tmp_path):
    with live_app(tmp_path, bundle_fn=toastmasters_bundle) as (client, manager, bundle, store):
        sid = first_toastmasters_speech(client, finish=None)
        wait_released(manager, store, sid)
        record = store.get_session(sid)
        assert record is not None and record["status"] == "paused" and "metrics" not in record
        with hello_resume(client, sid) as ws:
            ws.receive_json()
            restoring, _ = receive_json_until(ws, is_restoring("ready"))
            assert restoring["speech_ended"] is False
            ws.send_json({"type": "session.end", "ctrl_seq": 1})
            receive_until_state(ws, "ended")
        assert isinstance(bundle.llm, FakeLLM)
        assert bundle.llm.calls == []


def test_toastmasters_resume_after_finish_before_delivery_reruns_evaluation_once(tmp_path):
    with live_app(tmp_path, bundle_fn=lambda w: toastmasters_bundle(w, 5.0)) as (
        client,
        manager,
        bundle,
        store,
    ):
        sid = first_toastmasters_speech(client, finish="started")
        wait_released(manager, store, sid)
        record = store.get_session(sid)
        assert record is not None and record["status"] == "paused"
        assert record["metrics"]["total_words"] == 11
        assert not record.get("speech_eval_delivered")
        assert isinstance(bundle.llm, FakeLLM)
        calls_before, evals_before = len(bundle.llm.calls), len(eval_calls(bundle))
        bundle.llm.first_token_delay_s = 0.0

        with hello_resume(client, sid) as ws:
            ws.receive_json()
            _, seen = receive_json_until(ws, is_restoring("ready"))
            events, frames = _drain_eval(ws)
            assert frames
            assert len([m for m in [*seen, *events] if m.get("type") == "speech.metrics"]) == 1
            ws.send_json({"type": "session.end", "ctrl_seq": 5})
            receive_until_state(ws, "ended")
        assert len(bundle.llm.calls) == calls_before + 1
        assert len(eval_calls(bundle)) == evals_before + 1
        assert eval_calls(bundle)[-1][-1]["content"].count("Words: 11") == 1
        final = store.get_session(sid)
        assert final is not None and final["speech_eval_delivered"] is True


def _drain_eval(ws) -> tuple[list[dict], list]:
    from tests.unit.test_spoken_eval import _receive_eval_turn

    return _receive_eval_turn(ws, ack=True)


def test_toastmasters_resume_after_delivery_goes_to_listening_without_qa(tmp_path):
    with live_app(tmp_path, bundle_fn=toastmasters_bundle) as (client, manager, bundle, store):
        sid = first_toastmasters_speech(client, finish="delivered")
        wait_released(manager, store, sid)
        record = store.get_session(sid)
        assert record is not None and record["speech_eval_delivered"] is True
        assert isinstance(bundle.llm, FakeLLM)
        calls_before = len(bundle.llm.calls)
        with hello_resume(client, sid) as ws:
            ws.receive_json()
            ready, seen = receive_json_until(ws, is_restoring("ready"))
            assert ready["speech_ended"] is True and ready["speech_eval_delivered"] is True
            time.sleep(0.3)
            ws.send_json({"type": "toastmasters.finish_speech", "ctrl_seq": 1})
            info, _ = receive_json_until(ws, lambda m: m.get("type") == "info")
            assert info["code"] == "eval_already_given"
            ws.send_json({"type": "session.end", "ctrl_seq": 2})
            receive_until_state(ws, "ended")
        assert len(bundle.llm.calls) == calls_before


def test_conversation_restore_keeps_interrupted_prefix_and_full_utterances_when_trimmed():
    async def emit(_: dict) -> None:
        return None

    conv = Conversation(system_prompt="SYS", emit=emit)
    turns = [
        {"speaker": "agent", "text": "Opening.", "status": "final", "turn_id": 1, "played_ms": 500},
        {"speaker": "user", "text": "Answer one.", "status": "final", "turn_id": 1},
        {
            "speaker": "agent",
            "text": "Half a sen",
            "status": "interrupted",
            "turn_id": 2,
            "played_ms": 300,
        },
        {"speaker": "agent", "text": "", "status": "interrupted", "turn_id": 3, "played_ms": 40},
        {"speaker": "user", "text": "Answer two.", "status": "final", "turn_id": 3},
    ]
    conv.restore(turns, history_start=2)
    assert conv.history == [
        {"role": "assistant", "content": "Half a sen"},
        {"role": "user", "content": "Answer two."},
    ]
    assert [u.text for u in conv.utterances] == [
        "Opening.",
        "Answer one.",
        "Half a sen",
        "",
        "Answer two.",
    ]
    assert conv.utterances[2].status == "interrupted" and conv.utterances[2].played_ms == 300


def test_history_start_for_cap_keeps_newest_turns_and_uses_system_prompt_budget():
    turns = [{"speaker": "user", "text": "x" * 300} for _ in range(100)]
    start = history_start_for_cap("s" * 3000, turns, cap=2000)
    kept = len(turns) - start
    assert start == 91 and kept == 9
    assert history_start_for_cap("s", turns[:3], cap=2000) == 0
    assert restored_elapsed_ms({"active_duration_ms": 10}, 500) == 500
    assert restored_elapsed_ms({"active_duration_ms": 900}, 500) == 900


def test_resume_over_context_cap_trims_history_with_note_but_keeps_full_transcript(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ws_resume, "LIVE_CONTEXT_TOKEN_CAP", 1500)
    turns = []
    for idx in range(1, 21):
        speaker = "agent" if idx % 2 else "user"
        turns.append(
            {
                "speaker": speaker,
                "text": f"Turn number {idx}. " * 20,
                "status": "final",
                "turn_id": idx,
                "played_ms": 100 if speaker == "agent" else None,
                "at_ms": idx * 1000,
            }
        )
    store = SessionStore(tmp_path)
    store.save_session(paused_record(SGOOD, turns=turns, duration_ms=30_000))
    with live_app(tmp_path) as (client, manager, bundle, _):
        with hello_resume(client, SGOOD) as ws:
            ws.receive_json()
            receive_json_until(ws, is_restoring("ready"))
            assert isinstance(bundle.llm, FakeLLM)
            kv = "".join(bundle.llm.kv_state)
            assert kv.index("Conversation so far (summary):") < kv.index("assistant: ")
            assert "Turn number 20." in kv and "assistant: Turn number 1. " not in kv
            controller = manager.active_controller
            assert controller is not None
            assert len(controller.utterances) == 20 and len(controller.history) < 20
            ws.send_json({"type": "session.end", "ctrl_seq": 1})
            receive_until_state(ws, "ended")
        final = store.get_session(SGOOD)
        assert final is not None and len(final["transcript"]) == 20


async def test_paused_session_audio_is_never_compressed_until_it_ends(tmp_path):
    from tests.unit.test_audio_compress import SID, FakeTools, _seed
    from voice_agent.audio.compress import AudioCompressor

    store = SessionStore(tmp_path)
    audio_dir = _seed(store, status="paused")
    tools = FakeTools(audio_dir)
    compressor = AudioCompressor(store=store, has_live_session=lambda: False, tools=tools)

    await compressor.resume_pending()
    compressor.schedule(SID)
    await compressor.wait_idle(5)
    assert tools.events == []
    assert wav_files(audio_dir)

    store.update_session_fields(SID, {"status": "ended"})
    await compressor.resume_pending()
    await compressor.wait_idle(5)
    assert "encode" in tools.events
    await compressor.shutdown()


def test_recompress_endpoint_refuses_paused_sessions(tmp_path):
    from tests.unit.test_audio_compress import SID, _seed

    store = SessionStore(tmp_path)
    audio_dir = _seed(store, status="paused")
    with live_app(tmp_path) as (client, _manager, _bundle, _store):
        response = client.post(f"/api/sessions/{SID}/audio/recompress", headers=ORIGIN)
        assert response.status_code == 409
        assert response.json()["code"] == "session_paused"
    assert wav_files(audio_dir)


def test_audio_writer_resume_keeps_existing_segments_and_continues_numbering(tmp_path):
    audio_dir = tmp_path / "audio"
    first = SessionAudioWriter(audio_dir, min_free_bytes=0)
    assert first.start()
    first.write_user(b"\x01\x00" * 1600, 0)
    first.write_agent(b"\x02\x00" * 2400, 500, 1, 0)
    first.close()
    before = read_index(audio_dir)["segments"]
    assert [s["segment"] for s in before] == [1, 2]

    second = SessionAudioWriter(audio_dir, min_free_bytes=0)
    assert second.start(resume=True)
    second.write_user(b"\x03\x00" * 1600, 2000)
    summary = second.close()
    after = read_index(audio_dir)["segments"]
    assert after[:2] == before
    assert [s["segment"] for s in after] == [1, 2, 3]
    assert after[2]["start_session_ms"] == 2000 and after[2]["closed"] is True
    assert summary["recorded"] is True
    assert (audio_dir / "user_0003.wav").is_file()

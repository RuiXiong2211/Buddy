import base64
import io
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

from voice_agent.audio.layout import AUDIO_DIRNAME, empty_index, read_index, write_index
from voice_agent.http.app import create_app
from voice_agent.http.middleware import DEFAULT_PORT, SESSION_COOKIE_NAME
from voice_agent.search.index import SearchIndex
from voice_agent.storage.chat import get_chat_thread, make_chat_message, save_chat_thread
from voice_agent.storage.sessions import SessionStore
from voice_agent.storage.transfer import EXPORT_SCHEMA_VERSION

ORIGIN = f"http://127.0.0.1:{DEFAULT_PORT}"
HOST = f"127.0.0.1:{DEFAULT_PORT}"


def _small_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (20, 120, 220)).save(buf, format="PNG")
    return buf.getvalue()


def _setup_app(tmp_path: Path) -> tuple[SessionStore, TestClient, dict[str, str]]:
    store = SessionStore(tmp_path)
    app = create_app(
        port=DEFAULT_PORT,
        session_token="tok-transfer",
        session_store=store,
        web_dist_dir=None,
    )
    client = TestClient(app, base_url=ORIGIN)
    headers = {
        "host": HOST,
        "origin": ORIGIN,
        "cookie": f"{SESSION_COOKIE_NAME}=tok-transfer",
    }
    return store, client, headers


def _seed_session(store: SessionStore, sid: str, *, png_bytes: bytes | None = None) -> None:
    record = {
        "schema_version": 1,
        "id": sid,
        "mode": "system_design",
        "title": "Distributed cache",
        "topic": "Design a distributed cache",
        "persona": "staff_engineer",
        "started_at": "2026-04-11T09:00:00Z",
        "ended_at": "2026-04-11T09:20:00Z",
        "active_duration_ms": 1200000,
        "status": "ended",
        "turns": 2,
        "transcript": [
            {
                "speaker": "user",
                "text": "I would partition keys with consistent hashing.",
                "status": "final",
                "turn_id": 1,
                "played_ms": None,
                "at_ms": 1500,
            },
            {
                "speaker": "agent",
                "text": "What happens when a shard fails over?",
                "status": "final",
                "turn_id": 2,
                "played_ms": 1800,
                "at_ms": 4000,
            },
        ],
        "diagram_analysis": {"status": "done", "text": "Good cache topology."},
        "scorecard": {
            "status": "done",
            "overall": {"bar": "meets", "summary": "Solid design."},
            "overall_score": 3.8,
            "axes": [],
            "drills": [],
        },
        "written_evaluation": {"status": "none"},
        "audio": {
            "recorded": True,
            "duration_ms": 1200000,
            "compression": {"status": "done"},
            "bytes": 4096,
        },
    }
    store.save_session(record)
    store.save_workspace(
        sid,
        notes="LRU eviction per node.",
        diagram={"document": {"store": {"shape:1": {"type": "geo"}}}},
        diagram_png=png_bytes,
    )
    save_chat_thread(
        store,
        sid,
        [
            make_chat_message(
                role="user",
                content="Explain hot key mitigation.",
                message_id="m1",
                created_at="2026-04-11T09:21:00Z",
            ),
            make_chat_message(
                role="assistant",
                content="Use local L1 caching and key salting.",
                message_id="m2",
                created_at="2026-04-11T09:21:05Z",
            ),
        ],
    )


def test_export_schema_headers_streaming_and_png_threshold(tmp_path: Path) -> None:
    store, client, headers = _setup_app(tmp_path)
    sid = "20260411T090000Z-exp001"
    png = _small_png()
    _seed_session(store, sid, png_bytes=png)

    unauth = client.get(f"/api/sessions/{sid}/export", headers={"host": HOST})
    assert unauth.status_code == 403

    resp = client.get(f"/api/sessions/{sid}/export", headers=headers)
    assert resp.status_code == 200
    assert 'filename="transcript.json"' in resp.headers.get("content-disposition", "")
    body = resp.json()
    assert body["schema_version"] == EXPORT_SCHEMA_VERSION
    assert isinstance(body["exported_at"], str)
    assert isinstance(body["app_version"], str)
    assert body["session"]["id"] == sid
    assert body["session"]["persona"] == "staff_engineer"
    assert len(body["transcript"]) == 2
    assert body["notes"] == "LRU eviction per node."
    assert body["diagram"] == {"document": {"store": {"shape:1": {"type": "geo"}}}}
    assert body["diagram_analysis"]["status"] == "done"
    assert body["scorecard"]["status"] == "done"
    assert len(body["chat"]) == 2
    assert body["audio"] == {"recorded": True, "duration_ms": 1200000}
    assert base64.b64decode(body["diagram_png_base64"]) == png
    assert list(tmp_path.glob("*.tmp")) == []

    big_png = b"\x89PNG\r\n\x1a\n" + (b"\x00" * (2 * 1024 * 1024 + 16))
    sid_big = "20260411T090500Z-exp002"
    _seed_session(store, sid_big, png_bytes=big_png)
    big_resp = client.get(f"/api/sessions/{sid_big}/export", headers=headers)
    assert big_resp.status_code == 200
    assert "diagram_png_base64" not in big_resp.json()


def test_import_round_trip_idempotent_conflict_and_validation(tmp_path: Path) -> None:
    store, client, headers = _setup_app(tmp_path)
    sid = "20260411T090000Z-rt0001"
    _seed_session(store, sid, png_bytes=_small_png())

    before = store.get_session(sid)
    assert before is not None
    exported = client.get(f"/api/sessions/{sid}/export", headers=headers).json()

    no_origin = client.post(
        "/api/sessions/import",
        json=exported,
        headers={"host": HOST, "cookie": f"{SESSION_COOKIE_NAME}=tok-transfer"},
    )
    assert no_origin.status_code == 403

    idempotent = client.post("/api/sessions/import", json=exported, headers=headers)
    assert idempotent.status_code == 200
    assert idempotent.json() == {"id": sid, "created": False}

    mutated = {**exported, "notes": "Different notes that conflict."}
    conflict = client.post("/api/sessions/import", json=mutated, headers=headers)
    assert conflict.status_code == 409

    assert store.delete_session(sid) is True
    assert store.get_session(sid) is None

    reimported = client.post("/api/sessions/import", json=exported, headers=headers)
    assert reimported.status_code == 201
    assert reimported.json() == {"id": sid, "created": True}

    after = store.get_session(sid)
    assert after is not None
    assert after["imported"] is True
    assert after["status"] == "ended"
    assert after["audio"]["recorded"] is False
    assert after["title"] == before["title"]
    assert after["topic"] == before["topic"]
    assert after["persona"] == before["persona"]
    assert after["transcript"] == before["transcript"]
    assert after["notes"] == before["notes"]
    assert after["diagram"] == before["diagram"]
    assert after["diagram_analysis"] == before["diagram_analysis"]
    assert after["scorecard"] == before["scorecard"]
    assert after["has_diagram_png"] is True

    newer_ver = {**exported, "schema_version": EXPORT_SCHEMA_VERSION + 1}
    refused = client.post("/api/sessions/import", json=newer_ver, headers=headers)
    assert refused.status_code == 400
    assert refused.json()["code"] == "unsupported_schema_version"

    in_prog = {
        **exported,
        "session": {
            **exported["session"],
            "id": "20260411T100000Z-imp002",
            "status": "in_progress",
        },
        "diagram_analysis": {"status": "running"},
        "scorecard": {"status": "pending"},
    }
    forced = client.post("/api/sessions/import", json=in_prog, headers=headers)
    assert forced.status_code == 201
    rec = store.get_session("20260411T100000Z-imp002")
    assert rec is not None
    assert rec["status"] == "ended"
    assert rec["imported"] is True
    assert rec["diagram_analysis"] == {"status": "failed", "error": "interrupted"}
    assert rec["scorecard"] == {"status": "failed", "error": "interrupted"}


def test_import_as_copy_rewrites_ids_audio_manifest_and_search_index(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    search_index = SearchIndex(store)
    app = create_app(
        port=DEFAULT_PORT,
        session_token="tok-transfer",
        session_store=store,
        search_index=search_index,
        web_dist_dir=None,
    )
    client = TestClient(app, base_url=ORIGIN)
    headers = {
        "host": HOST,
        "origin": ORIGIN,
        "cookie": f"{SESSION_COOKIE_NAME}=tok-transfer",
    }

    sid = "20260411T090000Z-cpy001"
    _seed_session(store, sid, png_bytes=_small_png())
    store.save_workspace(
        sid,
        notes=f"See /api/sessions/{sid}/audio and {sid}:1 for reference.",
        diagram={"nodes": []},
        diagram_png=_small_png(),
    )
    save_chat_thread(
        store,
        sid,
        [make_chat_message(role="user", content=f"Ref /api/sessions/{sid}/diagram.png")],
    )
    orig_audio_dir = store.sessions_dir / sid / AUDIO_DIRNAME
    orig_audio_dir.mkdir(parents=True, exist_ok=True)
    write_index(
        orig_audio_dir,
        {
            "version": 1,
            "compressed": False,
            "segments": [
                {
                    "stream": "user",
                    "segment": 1,
                    "rate": 16000,
                    "start_session_ms": 0,
                    "samples": 16000,
                    "closed": True,
                }
            ],
        },
    )

    exported = client.get(f"/api/sessions/{sid}/export", headers=headers).json()
    default_resp = client.post("/api/sessions/import", json=exported, headers=headers)
    assert default_resp.status_code == 200
    assert default_resp.json() == {"id": sid, "created": False}

    copy_resp = client.post("/api/sessions/import?as_copy=1", json=exported, headers=headers)
    assert copy_resp.status_code == 201
    body = copy_resp.json()
    new_id = body["id"]
    assert new_id != sid
    assert body["created"] is True
    assert body["copied_from"] == sid

    copy_rec = store.get_session(new_id)
    assert copy_rec is not None
    assert copy_rec["title"] == "Distributed cache (copy)"
    assert copy_rec["imported"] is True
    assert f"/api/sessions/{new_id}/audio" in copy_rec["notes"]
    assert f"{new_id}:1" in copy_rec["notes"]
    assert sid not in copy_rec["notes"]

    copy_chat = get_chat_thread(store, new_id)
    assert len(copy_chat) == 1
    assert f"/api/sessions/{new_id}/diagram.png" in copy_chat[0]["content"]
    assert sid not in copy_chat[0]["content"]

    assert copy_rec["audio"]["recorded"] is False
    assert copy_rec["audio"]["formats"] == []
    copy_audio_dir = store.sessions_dir / new_id / AUDIO_DIRNAME
    assert read_index(copy_audio_dir) == empty_index()
    assert len(read_index(orig_audio_dir)["segments"]) == 1

    hits = client.get("/api/search?q=consistent+hashing", headers=headers).json()["hits"]
    hit_ids = {hit["session_id"] for hit in hits}
    assert sid in hit_ids
    assert new_id in hit_ids
    copy_hits = [hit for hit in hits if hit["session_id"] == new_id]
    assert copy_hits[0]["title"] == "Distributed cache (copy)"

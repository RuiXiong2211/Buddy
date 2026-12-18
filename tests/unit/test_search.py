import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from voice_agent.http.app import create_app
from voice_agent.http.middleware import DEFAULT_PORT, SESSION_COOKIE_NAME
from voice_agent.search.index import SEARCH_SCHEMA_VERSION, SearchIndex
from voice_agent.search.query import build_fts_query, build_snippet
from voice_agent.search.rebuild import main as rebuild_main
from voice_agent.storage.sessions import SessionStore

ORIGIN = f"http://127.0.0.1:{DEFAULT_PORT}"
HOST = f"127.0.0.1:{DEFAULT_PORT}"


def _make_record(
    session_id: str,
    *,
    mode: str = "system_design",
    title: str = "Rate limiter",
    transcript: list[dict[str, object]] | None = None,
    started_at: str = "2026-04-10T10:00:00Z",
) -> dict[str, object]:
    entries = transcript or [
        {
            "speaker": "user",
            "text": "Let us shard the token bucket across Redis nodes.",
            "status": "final",
            "turn_id": 1,
            "played_ms": None,
            "at_ms": 1200,
            "audio_start_ms": 1000,
            "audio_end_ms": 3400,
        },
        {
            "speaker": "agent",
            "text": "How do you avoid hot keys when a single tenant spikes?",
            "status": "final",
            "turn_id": 2,
            "played_ms": 2000,
            "at_ms": 5000,
        },
    ]
    return {
        "schema_version": 1,
        "id": session_id,
        "mode": mode,
        "title": title,
        "topic": title,
        "started_at": started_at,
        "ended_at": "2026-04-10T10:15:00Z",
        "active_duration_ms": 900000,
        "status": "ended",
        "turns": len(entries),
        "transcript": entries,
        "diagram_analysis": {
            "status": "done",
            "text": "Consistent hashing ring connects API gateways.",
        },
        "scorecard": {
            "status": "done",
            "overall": {"bar": "meets", "summary": "Strong backpressure strategy."},
            "axes": [],
            "drills": [],
        },
        "written_evaluation": {"status": "none"},
        "audio": {
            "recorded": False,
            "duration_ms": 0,
            "compression": {"status": "none"},
            "bytes": 0,
        },
    }


def _client_with_store(
    tmp_path: Path,
) -> tuple[SessionStore, SearchIndex, TestClient, dict[str, str]]:
    store = SessionStore(tmp_path)
    idx = SearchIndex(store)
    app = create_app(
        port=DEFAULT_PORT,
        session_token="tok-search",
        session_store=store,
        search_index=idx,
        web_dist_dir=None,
    )
    client = TestClient(app, base_url=ORIGIN)
    headers = {"host": HOST, "cookie": f"{SESSION_COOKIE_NAME}=tok-search"}
    return store, idx, client, headers


def test_search_index_lifecycle_update_delete_and_rebuild(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    idx = SearchIndex(store)
    store.set_change_hooks(on_changed=idx.index_session, on_deleted=idx.delete_session)

    sid = "20260410T100000Z-abc123"
    store.save_session(_make_record(sid))
    store.save_workspace(sid, notes="Use sliding window counters in memory.", diagram=None)

    res = idx.search("token bucket")
    assert len(res["hits"]) == 1
    hit = res["hits"][0]
    assert hit["session_id"] == sid
    assert hit["kind"] == "utterance"
    assert hit["turn"] == 1
    assert hit["speaker"] == "user"
    assert hit["at_ms"] == 1000
    assert "<mark>" not in hit["snippet"]
    assert len(hit["matches"]) >= 1

    notes_res = idx.search("sliding window")
    assert any(h["kind"] == "notes" for h in notes_res["hits"])
    da_res = idx.search("consistent hashing")
    assert any(h["kind"] == "diagram_analysis" for h in da_res["hits"])
    sc_res = idx.search("backpressure")
    assert any(h["kind"] == "scorecard" for h in sc_res["hits"])

    store.update_session_fields(
        sid,
        {
            "written_evaluation": {
                "status": "done",
                "commend_1": "Clear vocal projection throughout.",
                "recommend": "Pause before the punchline.",
                "commend_2": "Memorable closing story.",
                "summary": "Strong speech.",
                "focus_next": "Pacing.",
            }
        },
    )
    we_res = idx.search("punchline")
    assert any(h["kind"] == "written_evaluation" for h in we_res["hits"])

    assert store.delete_session(sid) is True
    assert idx.search("token bucket")["hits"] == []

    sid2 = "20260410T110000Z-def456"
    store.set_change_hooks(on_changed=None, on_deleted=None)
    store.save_session(_make_record(sid2, title="URL shortener"))
    assert idx.search("token bucket")["hits"] == []

    rc = rebuild_main(["--data-dir", str(tmp_path)])
    assert rc == 0
    rebuilt = idx.search("token bucket")
    assert len(rebuilt["hits"]) == 1
    assert rebuilt["hits"][0]["session_id"] == sid2


def test_corrupt_index_and_schema_version_mismatch_rebuilt(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    sid = "20260410T120000Z-cor123"
    store.save_session(_make_record(sid))
    idx = SearchIndex(store)

    idx.db_path.parent.mkdir(parents=True, exist_ok=True)
    idx.db_path.write_bytes(b"not a valid sqlite database at all")
    assert idx.needs_rebuild() is True
    thread = idx.start_background_rebuild_if_needed()
    assert thread is not None
    idx.wait_rebuild()
    assert idx.needs_rebuild() is False
    assert len(idx.search("token bucket")["hits"]) == 1

    conn = sqlite3.connect(str(idx.db_path))
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
        (str(SEARCH_SCHEMA_VERSION + 99),),
    )
    conn.commit()
    conn.close()
    assert idx.needs_rebuild() is True
    idx.rebuild()
    assert idx.needs_rebuild() is False
    assert len(idx.search("token bucket")["hits"]) == 1


def test_query_sanitizing_matrix_and_offsets(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    idx = SearchIndex(store)
    sid = "20260410T130000Z-san123"
    store.save_session(
        _make_record(
            sid,
            transcript=[
                {
                    "speaker": "user",
                    "text": "Café naïve 日本語 telemetry pipeline handles bursts.",
                    "status": "final",
                    "turn_id": 1,
                    "played_ms": None,
                    "at_ms": 500,
                }
            ],
        )
    )
    idx.rebuild()

    adversarial = [
        '"unclosed quote',
        "AND OR NOT NEAR",
        "***",
        '"""""',
        "---",
        "session_id:foo -bar +baz ^10",
        "(a OR b) AND NOT c",
        "' OR 1=1 --",
        '"; DROP TABLE search_docs; --',
        "a" * 500,
        "word " * 120,
        "café naïve",
        "日本語",
        "telemet",
    ]
    for q in adversarial:
        res = idx.search(q)
        assert isinstance(res["hits"], list)

    assert len(idx.search("telemet")["hits"]) == 1
    assert len(idx.search("café")["hits"]) == 1
    assert idx.search("' OR 1=1 --")["hits"] == []

    fts, tokens = build_fts_query("token buck")
    assert fts == '"token" "buck"*'
    assert tokens == ["token", "buck"]
    snippet, matches = build_snippet("The token bucket algorithm prevents spikes.", tokens)
    assert "<mark>" not in snippet
    extracted = [snippet[m["start"] : m["end"]].lower() for m in matches]
    assert extracted == ["token", "bucket"]


def test_search_http_endpoint_auth_mode_min_len_and_limit_cap(tmp_path: Path) -> None:
    store, idx, client, headers = _client_with_store(tmp_path)
    for i in range(60):
        sid = f"20260410T10{i:04d}Z-lim{i:03d}"
        mode = "toastmasters" if i % 2 == 0 else "system_design"
        store.save_session(
            _make_record(
                sid,
                mode=mode,
                title=f"Session {i}",
                transcript=[
                    {
                        "speaker": "user",
                        "text": f"Distributed consensus raft log entry number {i}.",
                        "status": "final",
                        "turn_id": 1,
                        "played_ms": None,
                        "at_ms": 100 * i,
                    }
                ],
            )
        )
    idx.rebuild()

    unauth = client.get("/api/search?q=consensus", headers={"host": HOST})
    assert unauth.status_code == 403

    short_resp = client.get("/api/search?q=c", headers=headers)
    assert short_resp.status_code == 200
    assert short_resp.json()["hits"] == []

    bad_mode = client.get("/api/search?q=consensus&mode=bogus", headers=headers)
    assert bad_mode.status_code == 400

    capped = client.get("/api/search?q=consensus&limit=200", headers=headers)
    assert capped.status_code == 200
    assert len(capped.json()["hits"]) == 50

    tm_only = client.get("/api/search?q=consensus&mode=toastmasters&limit=50", headers=headers)
    assert tm_only.status_code == 200
    tm_hits = tm_only.json()["hits"]
    assert len(tm_hits) == 30
    assert all(h["mode"] == "toastmasters" for h in tm_hits)

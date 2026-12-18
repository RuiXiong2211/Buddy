import json
import logging
import os
from datetime import UTC, datetime

import pytest

from voice_agent.storage import (
    DATA_DIR_ENV,
    MAX_DIAGRAM_PNG_BYTES,
    PNG_SIGNATURE,
    SCHEMA_VERSION,
    InvalidSessionIdError,
    PayloadTooLargeError,
    SessionNotFoundError,
    SessionStore,
    default_diagram_analysis,
    default_title_for,
    generate_session_id,
    is_valid_session_id,
    resolve_data_dir,
)

pytestmark = pytest.mark.unit


def _make_record(
    session_id: str,
    *,
    mode: str = "system_design",
    title: str = "Design a cache",
    started_at: str = "2026-12-10T10:00:00.000000Z",
    status: str = "ended",
    turns: int = 2,
) -> dict[str, object]:
    return {
        "schema_version": SCHEMA_VERSION,
        "id": session_id,
        "mode": mode,
        "title": title,
        "topic": title,
        "started_at": started_at,
        "ended_at": "2026-12-10T10:15:00.000000Z" if status == "ended" else None,
        "active_duration_ms": 900000,
        "status": status,
        "turns": turns,
        "transcript": [
            {
                "speaker": "agent",
                "text": "Where would you start?",
                "status": "final",
                "turn_id": 1,
                "played_ms": 1500,
                "at_ms": 0,
            },
            {
                "speaker": "user",
                "text": "Let us define the API.",
                "status": "final",
                "turn_id": 1,
                "played_ms": None,
                "at_ms": 4000,
            },
        ],
        "diagram_analysis": default_diagram_analysis(),
    }


def test_resolve_data_dir_env_and_default(monkeypatch, tmp_path):
    monkeypatch.delenv(DATA_DIR_ENV, raising=False)
    assert resolve_data_dir() == (tmp_path.home() / ".voice-agent")

    custom = tmp_path / "custom-data"
    monkeypatch.setenv(DATA_DIR_ENV, str(custom))
    assert resolve_data_dir() == custom
    assert resolve_data_dir(tmp_path / "explicit") == tmp_path / "explicit"


def test_default_titles_and_session_id_validation():
    assert default_title_for("system_design", None) == "System design interview"
    assert default_title_for("system_design", "   ") == "System design interview"
    assert default_title_for("toastmasters", "") == "Toastmasters speech"
    assert default_title_for("system_design", "  Rate limiter ") == "Rate limiter"

    sid = generate_session_id(datetime(2026, 12, 10, 14, 30, 5, tzinfo=UTC))
    assert sid.startswith("20261210T143005Z-")
    assert len(sid) == 23
    assert is_valid_session_id(sid) is True

    bad_ids = [
        "",
        "..",
        "../secret",
        "20261210T143005Z-abc123/../../etc",
        "20261210T143005Z-ABC123",
        "20261210T143005Z-ab_123",
        "20261210T143005Z-abc12",
        "20261210T143005Z-abc1234",
        "20261210T143005-abc123",
        "sess-1",
    ]
    for bad in bad_ids:
        assert is_valid_session_id(bad) is False


def test_store_rejects_traversal_and_invalid_ids(tmp_path):
    store = SessionStore(tmp_path)
    for bad in ("..", "../escape", "20261210T100000Z-abc123/..", "bad"):
        with pytest.raises(InvalidSessionIdError):
            store.get_session(bad)
        with pytest.raises(InvalidSessionIdError):
            store.delete_session(bad)
        with pytest.raises(InvalidSessionIdError):
            store.save_workspace(bad, notes="", diagram=None)
        with pytest.raises(InvalidSessionIdError):
            store.get_diagram_png(bad)
        with pytest.raises(InvalidSessionIdError):
            store.save_session({"id": bad})


def test_atomic_write_survives_simulated_crash_before_replace(tmp_path, monkeypatch):
    store = SessionStore(tmp_path)
    sid = "20261210T100000Z-abc123"
    original = _make_record(sid, title="Original title")
    store.save_session(original)

    def crash_replace(src, dst):
        raise OSError("simulated power loss before replace")

    monkeypatch.setattr(os, "replace", crash_replace)
    updated = _make_record(sid, title="Updated title that never replaces")
    with pytest.raises(OSError, match="simulated power loss"):
        store.save_session(updated)

    monkeypatch.undo()
    loaded = store.get_session(sid)
    assert loaded is not None
    assert loaded["title"] == "Original title"
    session_dir = store.sessions_dir / sid
    leftover_tmp = [p for p in session_dir.iterdir() if p.name.endswith(".tmp")]
    assert leftover_tmp == []


def test_list_order_mode_filter_and_corrupt_files_skipped(tmp_path, caplog):
    store = SessionStore(tmp_path)
    s1 = "20261210T080000Z-aaa111"
    s2 = "20261210T090000Z-bbb222"
    s3 = "20261210T100000Z-ccc333"
    s_corrupt = "20261210T110000Z-ddd444"
    s_bad_schema = "20261210T120000Z-eee555"

    store.save_session(
        _make_record(s1, mode="system_design", started_at="2026-12-10T08:00:00.000000Z")
    )
    store.save_session(
        _make_record(s2, mode="toastmasters", started_at="2026-12-10T09:00:00.000000Z")
    )
    store.save_session(
        _make_record(s3, mode="system_design", started_at="2026-12-10T10:00:00.000000Z")
    )

    corrupt_dir = store.sessions_dir / s_corrupt
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "session.json").write_text("{not valid json", encoding="utf-8")

    bad_schema_dir = store.sessions_dir / s_bad_schema
    bad_schema_dir.mkdir(parents=True)
    (bad_schema_dir / "session.json").write_text(
        json.dumps({"id": s_bad_schema, "mode": "system_design", "status": "bogus"}),
        encoding="utf-8",
    )

    with caplog.at_level(logging.WARNING, logger="voice_agent.storage.sessions"):
        all_items = store.list_sessions()

    assert [item["id"] for item in all_items] == [s3, s2, s1]
    assert any(s_corrupt in rec.message for rec in caplog.records)
    assert any(s_bad_schema in rec.message for rec in caplog.records)
    assert store.get_session(s_corrupt) is None

    sd_items = store.list_sessions(mode="system_design")
    assert [item["id"] for item in sd_items] == [s3, s1]
    tm_items = store.list_sessions(mode="toastmasters")
    assert [item["id"] for item in tm_items] == [s2]


def test_startup_recovery_pauses_sessions_with_content_and_abandons_empty_ones(tmp_path):
    store = SessionStore(tmp_path)
    s_live = "20261210T080000Z-111aaa"
    s_paused = "20261210T080100Z-222bbb"
    s_ended = "20261210T080200Z-333ccc"
    s_abandoned = "20261210T080300Z-444ddd"
    s_empty_live = "20261210T080400Z-555eee"
    s_empty_paused = "20261210T080500Z-666fff"

    store.save_session(_make_record(s_live, status="in_progress"))
    store.save_session(_make_record(s_paused, status="paused"))
    store.save_session(_make_record(s_ended, status="ended"))
    store.save_session(_make_record(s_abandoned, status="abandoned"))
    for sid, status in ((s_empty_live, "in_progress"), (s_empty_paused, "paused")):
        empty = _make_record(sid, status=status, turns=0)
        empty["transcript"] = []
        store.save_session(empty)

    assert store.recover_stale() == 3

    expected = {
        s_live: "paused",
        s_paused: "paused",
        s_ended: "ended",
        s_abandoned: "abandoned",
        s_empty_live: "abandoned",
        s_empty_paused: "abandoned",
    }
    for sid, status in expected.items():
        record = store.get_session(sid)
        assert record is not None and record["status"] == status
        assert record["resumable"] is (status == "paused")
    summaries = {item["id"]: item for item in store.list_sessions()}
    assert summaries[s_live]["resumable"] is True
    assert summaries[s_empty_live]["resumable"] is False
    assert store.recover_stale() == 0


def test_workspace_diagram_png_limits_and_delete(tmp_path):
    store = SessionStore(tmp_path)
    sid = "20261210T100000Z-fff999"

    with pytest.raises(SessionNotFoundError):
        store.save_workspace(sid, notes="hi", diagram=None)

    store.save_session(_make_record(sid))
    initial = store.get_session(sid)
    assert initial is not None
    assert initial["notes"] == ""
    assert initial["diagram"] is None
    assert initial["has_diagram_png"] is False
    assert initial["diagram_analysis"] == {"status": "none"}
    assert store.get_diagram_png(sid) is None

    png = PNG_SIGNATURE + b"\x00\x00\x00\rIHDR"
    store.save_workspace(sid, notes="Redis + Postgres", diagram={"shapes": 2}, diagram_png=png)
    after = store.get_session(sid)
    assert after is not None
    assert after["notes"] == "Redis + Postgres"
    assert after["diagram"] == {"shapes": 2}
    assert after["has_diagram_png"] is True
    assert store.get_diagram_png(sid) == png

    with pytest.raises(PayloadTooLargeError):
        store.save_workspace(
            sid,
            notes="too big",
            diagram=None,
            diagram_png=PNG_SIGNATURE + b"\x00" * MAX_DIAGRAM_PNG_BYTES,
        )

    assert store.delete_session(sid) is True
    assert store.delete_session(sid) is False
    assert store.get_session(sid) is None
    assert not (store.sessions_dir / sid).exists()

import contextlib
import logging
import os
import sqlite3
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from voice_agent.fsutil import ensure_private_dir
from voice_agent.search.query import build_fts_query, build_snippet
from voice_agent.storage.record import summary_from_record
from voice_agent.storage.sessions import SessionStore, is_valid_session_id, utc_iso

logger = logging.getLogger(__name__)

INDEX_FILENAME = "index.sqlite"
PRIVATE_FILE_MODE = 0o600
SEARCH_SCHEMA_VERSION = 1
MAX_SEARCH_LIMIT = 50
DEFAULT_SEARCH_LIMIT = 20

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions_meta (
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    mode TEXT NOT NULL,
    started_at TEXT NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS search_docs USING fts5(
    session_id UNINDEXED,
    kind UNINDEXED,
    turn UNINDEXED,
    speaker UNINDEXED,
    at_ms UNINDEXED,
    text,
    tokenize='unicode61 remove_diacritics 2'
);
"""


def _strict_int(value: Any) -> int:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    return 0


def _scorecard_text(scorecard: Mapping[str, Any]) -> str:
    if scorecard.get("status") != "done":
        return ""
    parts: list[str] = []
    overall = scorecard.get("overall")
    if isinstance(overall, Mapping) and isinstance(overall.get("summary"), str):
        parts.append(overall["summary"])
    axes = scorecard.get("axes")
    if isinstance(axes, list):
        for axis in axes:
            if not isinstance(axis, Mapping):
                continue
            for key in ("summary", "gap"):
                val = axis.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())
    drills = scorecard.get("drills")
    if isinstance(drills, list):
        for drill in drills:
            if not isinstance(drill, Mapping):
                continue
            for key in ("title", "task", "success"):
                val = drill.get(key)
                if isinstance(val, str) and val.strip():
                    parts.append(val.strip())
    return "\n".join(parts).strip()


def _written_eval_text(evaluation: Mapping[str, Any]) -> str:
    if evaluation.get("status") != "done":
        return ""
    parts: list[str] = []
    for key in ("commend_1", "recommend", "commend_2", "summary", "focus_next"):
        val = evaluation.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val.strip())
    return "\n".join(parts).strip()


def _extract_docs(record: Mapping[str, Any]) -> list[tuple[str, str, int, str, int, str]]:
    session_id = str(record["id"])
    docs: list[tuple[str, str, int, str, int, str]] = []
    transcript = record.get("transcript")
    if isinstance(transcript, list):
        for idx, entry in enumerate(transcript, start=1):
            if not isinstance(entry, Mapping):
                continue
            text = str(entry.get("text") or "").strip()
            if not text:
                continue
            speaker = str(entry.get("speaker") or "")
            raw_audio_start = entry.get("audio_start_ms")
            if isinstance(raw_audio_start, int) and not isinstance(raw_audio_start, bool):
                at_ms = max(0, raw_audio_start)
            else:
                at_ms = _strict_int(entry.get("at_ms"))
            docs.append((session_id, "utterance", idx, speaker, at_ms, text))
    notes = str(record.get("notes") or "").strip()
    if notes:
        docs.append((session_id, "notes", 0, "", 0, notes))
    diagram_analysis = record.get("diagram_analysis")
    if isinstance(diagram_analysis, Mapping) and diagram_analysis.get("status") == "done":
        da_text = str(diagram_analysis.get("text") or "").strip()
        if da_text:
            docs.append((session_id, "diagram_analysis", 0, "", 0, da_text))
    scorecard = record.get("scorecard")
    if isinstance(scorecard, Mapping):
        sc_text = _scorecard_text(scorecard)
        if sc_text:
            docs.append((session_id, "scorecard", 0, "", 0, sc_text))
    written_eval = record.get("written_evaluation")
    if isinstance(written_eval, Mapping):
        we_text = _written_eval_text(written_eval)
        if we_text:
            docs.append((session_id, "written_evaluation", 0, "", 0, we_text))
    return docs


class SearchIndex:
    def __init__(self, store: SessionStore) -> None:
        self._store = store
        self._db_path = store.data_dir / INDEX_FILENAME
        self._lock = threading.Lock()
        self._rebuild_thread: threading.Thread | None = None

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        ensure_private_dir(self._store.data_dir)
        conn = sqlite3.connect(str(self._db_path), timeout=5.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _tighten_db_files(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            path = Path(f"{self._db_path}{suffix}")
            if path.is_file():
                with contextlib.suppress(OSError):
                    os.chmod(path, PRIVATE_FILE_MODE)

    def _unlink_db_files(self) -> None:
        for suffix in ("", "-wal", "-shm"):
            with contextlib.suppress(OSError):
                Path(f"{self._db_path}{suffix}").unlink()

    def _schema_ok_conn(self, conn: sqlite3.Connection) -> bool:
        check = conn.execute("PRAGMA quick_check").fetchone()
        if not check or check[0] != "ok":
            return False
        row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if not row or row[0] != str(SEARCH_SCHEMA_VERSION):
            return False
        tables = {
            r[0]
            for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        return {"meta", "sessions_meta", "search_docs"}.issubset(tables)

    def needs_rebuild(self) -> bool:
        if not self._db_path.is_file():
            return True
        try:
            with contextlib.closing(sqlite3.connect(str(self._db_path), timeout=5.0)) as conn:
                return not self._schema_ok_conn(conn)
        except sqlite3.DatabaseError:
            return True

    def _init_fresh_db(self) -> sqlite3.Connection:
        self._unlink_db_files()
        conn = self._connect()
        conn.executescript(_CREATE_SQL)
        conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
            ("schema_version", str(SEARCH_SCHEMA_VERSION)),
        )
        conn.commit()
        self._tighten_db_files()
        return conn

    def _write_session_rows(self, conn: sqlite3.Connection, record: Mapping[str, Any]) -> None:
        session_id = str(record["id"])
        conn.execute("DELETE FROM search_docs WHERE session_id = ?", (session_id,))
        conn.execute(
            "INSERT OR REPLACE INTO sessions_meta(session_id, title, mode, started_at) "
            "VALUES (?, ?, ?, ?)",
            (session_id, str(record["title"]), str(record["mode"]), str(record["started_at"])),
        )
        docs = _extract_docs(record)
        if docs:
            conn.executemany(
                "INSERT INTO search_docs(session_id, kind, turn, speaker, at_ms, text) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                docs,
            )

    def rebuild(self) -> int:
        with self._lock:
            conn = self._init_fresh_db()
            count = 0
            try:
                sessions_dir = self._store.sessions_dir
                if sessions_dir.is_dir():
                    for entry in sessions_dir.iterdir():
                        if not entry.is_dir() or not is_valid_session_id(entry.name):
                            continue
                        record = self._store.get_session(entry.name)
                        if record is None:
                            continue
                        self._write_session_rows(conn, record)
                        count += 1
                conn.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)",
                    ("rebuilt_at", utc_iso()),
                )
                conn.commit()
                self._tighten_db_files()
            finally:
                conn.close()
            return count

    def start_background_rebuild_if_needed(self) -> threading.Thread | None:
        if not self.needs_rebuild():
            return None

        def _runner() -> None:
            try:
                indexed = self.rebuild()
                logger.info("search index rebuilt (%d session(s))", indexed)
            except Exception:
                logger.exception("background search index rebuild failed")

        thread = threading.Thread(target=_runner, name="search-index-rebuild", daemon=True)
        self._rebuild_thread = thread
        thread.start()
        return thread

    def wait_rebuild(self, timeout_s: float = 10.0) -> None:
        thread = self._rebuild_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout_s)

    def index_session(self, session_id: str) -> None:
        record = self._store.get_session(session_id)
        if record is None:
            self.delete_session(session_id)
            return
        with self._lock:
            if not self._db_path.is_file():
                conn = self._init_fresh_db()
            else:
                try:
                    conn = self._connect()
                    if not self._schema_ok_conn(conn):
                        conn.close()
                        conn = self._init_fresh_db()
                except sqlite3.DatabaseError:
                    conn = self._init_fresh_db()
            try:
                self._write_session_rows(conn, record)
                conn.commit()
                self._tighten_db_files()
            finally:
                conn.close()

    def delete_session(self, session_id: str) -> None:
        with self._lock:
            if not self._db_path.is_file():
                return
            try:
                with contextlib.closing(self._connect()) as conn:
                    if not self._schema_ok_conn(conn):
                        return
                    conn.execute("DELETE FROM search_docs WHERE session_id = ?", (session_id,))
                    conn.execute("DELETE FROM sessions_meta WHERE session_id = ?", (session_id,))
                    conn.commit()
            except sqlite3.DatabaseError:
                logger.warning("skipping search delete on corrupt index for %s", session_id)

    def search(
        self,
        query: str,
        *,
        mode: str | None = None,
        limit: int = DEFAULT_SEARCH_LIMIT,
    ) -> dict[str, Any]:
        capped_limit = max(1, min(limit, MAX_SEARCH_LIMIT))
        fts_query, tokens = build_fts_query(query)
        if not fts_query:
            return {"hits": [], "sessions": {}}
        if not self._db_path.is_file():
            return {"hits": [], "sessions": {}}
        sql = (
            "SELECT d.session_id, m.title, m.mode, m.started_at, "
            "d.kind, d.turn, d.speaker, d.at_ms, d.text "
            "FROM search_docs d "
            "JOIN sessions_meta m ON m.session_id = d.session_id "
            "WHERE search_docs MATCH ? "
        )
        params: list[Any] = [fts_query]
        if mode is not None:
            sql += "AND m.mode = ? "
            params.append(mode)
        sql += "ORDER BY bm25(search_docs) ASC, m.started_at DESC LIMIT ?"
        params.append(capped_limit)
        try:
            with contextlib.closing(sqlite3.connect(str(self._db_path), timeout=5.0)) as conn:
                rows = conn.execute(sql, params).fetchall()
        except sqlite3.DatabaseError as exc:
            logger.warning("search query failed: %s", exc)
            return {"hits": [], "sessions": {}}
        hits: list[dict[str, Any]] = []
        sessions_cache: dict[str, dict[str, Any]] = {}
        for session_id, title, row_mode, started_at, kind, turn, speaker, at_ms, text in rows:
            snippet, matches = build_snippet(str(text), tokens)
            hits.append(
                {
                    "session_id": str(session_id),
                    "title": str(title),
                    "mode": str(row_mode),
                    "started_at": str(started_at),
                    "kind": str(kind),
                    "turn": int(turn),
                    "speaker": str(speaker),
                    "at_ms": int(at_ms),
                    "snippet": snippet,
                    "matches": matches,
                }
            )
            if session_id not in sessions_cache:
                record = self._store.get_session(str(session_id))
                if record is not None:
                    sessions_cache[str(session_id)] = summary_from_record(record)
        return {"hits": hits, "sessions": sessions_cache}

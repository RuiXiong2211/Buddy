import json
import logging
import os
import re
import secrets
import shutil
import string
import threading
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from voice_agent.audio.layout import AUDIO_DIRNAME, OPUS_NAME, has_wavs
from voice_agent.audio.recovery import recover_audio_dir
from voice_agent.fsutil import (
    PRIVATE_DIR_MODE,
    _fsync_dir,
    _tighten_dir,
    atomic_write_bytes,
    atomic_write_json,
    ensure_private_dir,
)
from voice_agent.storage.record import (
    DEFAULT_TITLES,
    SCHEMA_VERSION,
    VALID_MODES,
    VALID_STATUSES,
    default_diagram_analysis,
    default_status_block,
    default_title_for,
    has_content,
    is_resumable,
    normalize_session_record,
    summary_from_record,
)

logger = logging.getLogger(__name__)

DATA_DIR_ENV = "VOICE_AGENT_DATA_DIR"
DEFAULT_DATA_DIR = Path("~/.voice-agent")
MAX_WORKSPACE_BODY_BYTES = 8 * 1024 * 1024
MAX_DIAGRAM_PNG_BYTES = 6 * 1024 * 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SESSION_ID_RE = re.compile(r"^\d{8}T\d{6}Z-[a-z0-9]{6}$")
_ID_ALPHABET = string.ascii_lowercase + string.digits
_RECOVERABLE_JOB_FIELDS = ("diagram_analysis", "scorecard", "written_evaluation")

__all__ = [
    "DATA_DIR_ENV",
    "DEFAULT_DATA_DIR",
    "DEFAULT_TITLES",
    "MAX_DIAGRAM_PNG_BYTES",
    "MAX_WORKSPACE_BODY_BYTES",
    "PNG_SIGNATURE",
    "PRIVATE_DIR_MODE",
    "SCHEMA_VERSION",
    "SESSION_ID_RE",
    "VALID_MODES",
    "VALID_STATUSES",
    "InvalidSessionIdError",
    "PayloadTooLargeError",
    "SessionNotFoundError",
    "SessionStore",
    "atomic_write_bytes",
    "atomic_write_json",
    "default_diagram_analysis",
    "default_status_block",
    "default_title_for",
    "ensure_private_dir",
    "generate_session_id",
    "is_valid_session_id",
    "resolve_data_dir",
    "utc_iso",
]


class InvalidSessionIdError(ValueError):
    pass


class SessionNotFoundError(FileNotFoundError):
    pass


class PayloadTooLargeError(ValueError):
    pass


def resolve_data_dir(data_dir: Path | str | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir).expanduser()
    raw = os.environ.get(DATA_DIR_ENV, "").strip()
    if raw:
        return Path(raw).expanduser()
    return DEFAULT_DATA_DIR.expanduser()


def is_valid_session_id(session_id: str) -> bool:
    return bool(SESSION_ID_RE.fullmatch(session_id))


def generate_session_id(now_utc: datetime | None = None) -> str:
    stamp = (now_utc or datetime.now(UTC)).astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = "".join(secrets.choice(_ID_ALPHABET) for _ in range(6))
    return f"{stamp}-{suffix}"


def utc_iso(dt: datetime | None = None) -> str:
    return (dt or datetime.now(UTC)).astimezone(UTC).isoformat().replace("+00:00", "Z")


class SessionStore:
    def __init__(self, data_dir: Path | str | None = None) -> None:
        self._data_dir = resolve_data_dir(data_dir)
        self._sessions_dir = self._data_dir / "sessions"
        self._update_lock = threading.Lock()
        self._on_session_changed: Callable[[str], None] | None = None
        self._on_session_deleted: Callable[[str], None] | None = None

    def set_change_hooks(
        self,
        *,
        on_changed: Callable[[str], None] | None = None,
        on_deleted: Callable[[str], None] | None = None,
    ) -> None:
        self._on_session_changed = on_changed
        self._on_session_deleted = on_deleted

    def _notify_changed(self, session_id: str) -> None:
        hook = self._on_session_changed
        if hook is None:
            return
        try:
            hook(session_id)
        except Exception:
            logger.exception("session change hook failed for %s", session_id)

    def _notify_deleted(self, session_id: str) -> None:
        hook = self._on_session_deleted
        if hook is None:
            return
        try:
            hook(session_id)
        except Exception:
            logger.exception("session delete hook failed for %s", session_id)

    @property
    def data_dir(self) -> Path:
        return self._data_dir

    @property
    def sessions_dir(self) -> Path:
        return self._sessions_dir

    def secure_permissions(self) -> None:
        for directory in (self._data_dir, self._sessions_dir):
            if directory.is_dir():
                _tighten_dir(directory)
        if not self._sessions_dir.is_dir():
            return
        for entry in self._sessions_dir.iterdir():
            if entry.is_dir() and is_valid_session_id(entry.name):
                _tighten_dir(entry)

    def _session_dir(self, session_id: str) -> Path:
        if not is_valid_session_id(session_id):
            raise InvalidSessionIdError(f"invalid session id: {session_id!r}")
        return self._sessions_dir / session_id

    def session_exists(self, session_id: str) -> bool:
        return (self._session_dir(session_id) / "session.json").is_file()

    def save_session(self, record: Mapping[str, Any]) -> None:
        session_id = record.get("id")
        if not isinstance(session_id, str):
            raise InvalidSessionIdError("missing session id")
        target = self._session_dir(session_id) / "session.json"
        atomic_write_json(target, record, indent=2)
        self._notify_changed(session_id)

    def _read_session_file(self, session_id: str, path: Path) -> dict[str, Any] | None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("skipping corrupt session file %s: %s", path, exc)
            return None
        record = normalize_session_record(session_id, raw)
        if record is None:
            logger.warning("skipping invalid session record in %s", path)
            return None
        return record

    def _read_workspace(self, session_dir: Path) -> tuple[str, dict[str, Any] | None]:
        ws_path = session_dir / "workspace.json"
        if not ws_path.is_file():
            return "", None
        try:
            raw = json.loads(ws_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("ignoring corrupt workspace file %s: %s", ws_path, exc)
            return "", None
        if not isinstance(raw, dict):
            logger.warning("ignoring invalid workspace payload in %s", ws_path)
            return "", None
        raw_notes = raw.get("notes")
        notes = raw_notes if isinstance(raw_notes, str) else ""
        raw_diagram = raw.get("diagram")
        diagram: dict[str, Any] | None = raw_diagram if isinstance(raw_diagram, dict) else None
        return notes, diagram

    def list_sessions(self, *, mode: str | None = None) -> list[dict[str, Any]]:
        if not self._sessions_dir.is_dir():
            return []
        items: list[dict[str, Any]] = []
        for entry in self._sessions_dir.iterdir():
            if not entry.is_dir() or not is_valid_session_id(entry.name):
                continue
            spath = entry / "session.json"
            if not spath.is_file():
                continue
            record = self._read_session_file(entry.name, spath)
            if record is None:
                continue
            if mode is not None and record["mode"] != mode:
                continue
            items.append(summary_from_record(record))
        items.sort(key=lambda item: (item["started_at"], item["id"]), reverse=True)
        return items

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        sdir = self._session_dir(session_id)
        spath = sdir / "session.json"
        if not spath.is_file():
            return None
        record = self._read_session_file(session_id, spath)
        if record is None:
            return None
        notes, diagram = self._read_workspace(sdir)
        record["notes"] = notes
        record["diagram"] = diagram
        record["has_diagram_png"] = (sdir / "diagram.png").is_file()
        record["resumable"] = is_resumable(record)
        record["audio"]["formats"] = self._audio_formats(sdir / AUDIO_DIRNAME)
        return record

    def _audio_formats(self, audio_dir: Path) -> list[str]:
        formats = ["opus"] if (audio_dir / OPUS_NAME).is_file() else []
        return [*formats, "wav"] if has_wavs(audio_dir) else formats

    def save_workspace(
        self,
        session_id: str,
        *,
        notes: str,
        diagram: dict[str, Any] | None,
        diagram_png: bytes | None = None,
    ) -> None:
        sdir = self._session_dir(session_id)
        if not (sdir / "session.json").is_file():
            raise SessionNotFoundError(session_id)
        if diagram_png is not None and len(diagram_png) > MAX_DIAGRAM_PNG_BYTES:
            raise PayloadTooLargeError("diagram_png exceeds 6 MB limit")
        atomic_write_json(sdir / "workspace.json", {"notes": notes, "diagram": diagram})
        if diagram_png is not None:
            atomic_write_bytes(sdir / "diagram.png", diagram_png)
        self._notify_changed(session_id)

    def has_diagram_png(self, session_id: str) -> bool:
        sdir = self._session_dir(session_id)
        return (sdir / "session.json").is_file() and (sdir / "diagram.png").is_file()

    def get_diagram_png(self, session_id: str) -> bytes | None:
        sdir = self._session_dir(session_id)
        if not (sdir / "session.json").is_file():
            return None
        png_path = sdir / "diagram.png"
        if not png_path.is_file():
            return None
        return png_path.read_bytes()

    def update_session_fields(self, session_id: str, fields: Mapping[str, Any]) -> bool:
        with self._update_lock:
            return self._update_session_fields(session_id, fields)

    def _update_session_fields(self, session_id: str, fields: Mapping[str, Any]) -> bool:
        sdir = self._session_dir(session_id)
        spath = sdir / "session.json"
        if not spath.is_file():
            return False
        record = self._read_session_file(session_id, spath)
        if record is None:
            return False
        for key, value in fields.items():
            record[key] = dict(value) if isinstance(value, Mapping) else value
        self.save_session(record)
        return True

    def update_audio_block(self, session_id: str, fields: Mapping[str, Any]) -> bool:
        with self._update_lock:
            spath = self._session_dir(session_id) / "session.json"
            record = self._read_session_file(session_id, spath) if spath.is_file() else None
            if record is None:
                return False
            record["audio"] = {**record["audio"], **fields}
            self.save_session(record)
            return True

    def update_diagram_analysis(self, session_id: str, analysis: Mapping[str, Any]) -> bool:
        return self.update_session_fields(session_id, {"diagram_analysis": dict(analysis)})

    def update_scorecard(self, session_id: str, scorecard: Mapping[str, Any]) -> bool:
        return self.update_session_fields(session_id, {"scorecard": dict(scorecard)})

    def update_written_evaluation(self, session_id: str, evaluation: Mapping[str, Any]) -> bool:
        return self.update_session_fields(session_id, {"written_evaluation": dict(evaluation)})

    def update_metrics(self, session_id: str, metrics: Mapping[str, Any]) -> bool:
        return self.update_session_fields(session_id, {"metrics": dict(metrics)})

    def delete_session(self, session_id: str) -> bool:
        sdir = self._session_dir(session_id)
        if not sdir.exists():
            return False
        shutil.rmtree(sdir)
        if self._sessions_dir.is_dir():
            _fsync_dir(self._sessions_dir)
        self._notify_deleted(session_id)
        return True

    def _recover_audio(self, session_dir: Path, record: dict[str, Any], resumable: bool) -> bool:
        summary = recover_audio_dir(session_dir / AUDIO_DIRNAME)
        if summary is None or not summary["has_wavs"]:
            return False
        audio = record["audio"]
        status = audio["compression"].get("status")
        if audio["recorded"] and status in ("pending", "done", "failed") and not resumable:
            return False
        pending = summary["recorded"] and not resumable
        record["audio"] = {
            "recorded": summary["recorded"],
            "duration_ms": summary["duration_ms"],
            "bytes": summary["bytes"],
            "compression": {"status": "pending" if pending else "none"},
        }
        return True

    def _recover_entry(self, entry: Path, record: dict[str, Any]) -> bool:
        interrupted = record["status"] in ("in_progress", "paused")
        resumable = interrupted and has_content(record)
        changed = self._recover_audio(entry, record, resumable)
        if interrupted:
            new_status = "paused" if resumable else "abandoned"
            changed = changed or record["status"] != new_status
            record["status"] = new_status
        for field in _RECOVERABLE_JOB_FIELDS:
            job_status = record[field].get("status")
            if job_status in ("pending", "running"):
                record[field] = {"status": "failed", "error": "interrupted"}
                changed = True
        if changed:
            self.save_session(record)
        from voice_agent.storage.images import recover_image_reviews

        images_changed = recover_image_reviews(entry)
        return changed or images_changed

    def recover_session(self, session_id: str) -> bool:
        entry = self._session_dir(session_id)
        spath = entry / "session.json"
        record = self._read_session_file(session_id, spath) if spath.is_file() else None
        return record is not None and self._recover_entry(entry, record)

    def read_status(self, session_id: str) -> str | None:
        spath = self._session_dir(session_id) / "session.json"
        record = self._read_session_file(session_id, spath) if spath.is_file() else None
        return None if record is None else record["status"]

    def recover_stale(self) -> int:
        if not self._sessions_dir.is_dir():
            return 0
        recovered = 0
        for entry in self._sessions_dir.iterdir():
            if not entry.is_dir() or not is_valid_session_id(entry.name):
                continue
            spath = entry / "session.json"
            if not spath.is_file():
                continue
            record = self._read_session_file(entry.name, spath)
            if record is not None and self._recover_entry(entry, record):
                recovered += 1
        return recovered

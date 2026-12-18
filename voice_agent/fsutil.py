import contextlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from voice_agent.audio.fsync import full_fsync

PRIVATE_DIR_MODE = 0o700


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        full_fsync(fd)
    finally:
        os.close(fd)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        written += os.write(fd, view[written:])


def _tighten_dir(directory: Path) -> None:
    if directory.stat().st_mode & 0o077:
        directory.chmod(PRIVATE_DIR_MODE)


def ensure_private_dir(directory: Path) -> None:
    missing: list[Path] = []
    current = directory
    while not current.exists():
        missing.append(current)
        current = current.parent
    for path in reversed(missing):
        path.mkdir(mode=PRIVATE_DIR_MODE, exist_ok=True)
    if not missing:
        _tighten_dir(directory)


def atomic_write_bytes(target: Path, data: bytes) -> None:
    ensure_private_dir(target.parent)
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=target.parent)
    tmp_path = Path(raw_tmp)
    closed = False
    try:
        _write_all(fd, data)
        full_fsync(fd)
        os.close(fd)
        closed = True
        os.replace(tmp_path, target)
    except BaseException:
        if not closed:
            os.close(fd)
        with contextlib.suppress(OSError):
            tmp_path.unlink()
        raise
    _fsync_dir(target.parent)


def atomic_write_json(
    target: Path, payload: Mapping[str, Any], *, indent: int | None = None
) -> None:
    if indent is None:
        raw = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    else:
        raw = json.dumps(payload, ensure_ascii=False, indent=indent)
    atomic_write_bytes(target, (raw + "\n").encode("utf-8"))

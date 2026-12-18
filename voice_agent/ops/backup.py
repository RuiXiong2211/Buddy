import argparse
import contextlib
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

from voice_agent.storage.sessions import PRIVATE_DIR_MODE, is_valid_session_id, resolve_data_dir

KEEP_DEFAULT = 14
MIN_FREE_BYTES = 2 * 1024**3
BACKUP_NAME = re.compile(r"^sessions-\d{8}-\d{6}\.tar\.(zst|gz)$")
EXIT_REFUSED = 2


class BackupError(RuntimeError):
    pass


def disk_free_bytes(path: Path) -> int:
    return shutil.disk_usage(path).free


def _skip_partial(info: tarfile.TarInfo) -> tarfile.TarInfo | None:
    return None if info.name.endswith(".tmp") else info


def _add_sessions(tar: tarfile.TarFile, sessions_dir: Path) -> None:
    tar.add(sessions_dir, arcname="sessions", filter=_skip_partial)


def _compress_zstd(sessions_dir: Path, out_fd: int) -> None:
    with os.fdopen(os.dup(out_fd), "wb") as out:
        proc = subprocess.Popen(["zstd", "-q", "-T0", "-c"], stdin=subprocess.PIPE, stdout=out)
        assert proc.stdin is not None
        try:
            with tarfile.open(fileobj=proc.stdin, mode="w|") as tar:
                _add_sessions(tar, sessions_dir)
        finally:
            proc.stdin.close()
            code = proc.wait()
    if code != 0:
        raise BackupError(f"zstd failed with exit code {code}")


def _compress_gzip(sessions_dir: Path, out_fd: int) -> None:
    with os.fdopen(os.dup(out_fd), "wb") as out, tarfile.open(fileobj=out, mode="w:gz") as tar:
        _add_sessions(tar, sessions_dir)


def list_backups(backup_dir: Path) -> list[Path]:
    if not backup_dir.is_dir():
        return []
    return sorted(p for p in backup_dir.iterdir() if BACKUP_NAME.match(p.name))


def prune_backups(backup_dir: Path, keep: int) -> int:
    old = list_backups(backup_dir)[:-keep] if keep > 0 else list_backups(backup_dir)
    for path in old:
        path.unlink()
    return len(old)


def _count_sessions(sessions_dir: Path) -> int:
    return sum(1 for e in sessions_dir.iterdir() if e.is_dir() and is_valid_session_id(e.name))


def create_backup(
    data_dir: Path,
    backup_dir: Path,
    *,
    keep: int = KEEP_DEFAULT,
    min_free_bytes: int = MIN_FREE_BYTES,
    free_bytes_fn: Callable[[Path], int] = disk_free_bytes,
    use_zstd: bool | None = None,
    now: time.struct_time | None = None,
) -> tuple[Path | None, int]:
    sessions_dir = data_dir / "sessions"
    if not sessions_dir.is_dir():
        return None, 0
    backup_dir.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    free = free_bytes_fn(backup_dir)
    if free < min_free_bytes:
        raise BackupError(f"refusing to back up: {free} bytes free, need {min_free_bytes}")
    zstd = shutil.which("zstd") is not None if use_zstd is None else use_zstd
    suffix = "tar.zst" if zstd else "tar.gz"
    stamp = time.strftime("%Y%m%d-%H%M%S", now or time.localtime())
    final = backup_dir / f"sessions-{stamp}.{suffix}"
    fd, raw_tmp = tempfile.mkstemp(prefix=f".{final.name}.", suffix=".tmp", dir=backup_dir)
    tmp = Path(raw_tmp)
    try:
        (_compress_zstd if zstd else _compress_gzip)(sessions_dir, fd)
        os.fsync(fd)
        os.replace(tmp, final)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    finally:
        os.close(fd)
    return final, _count_sessions(sessions_dir)


@contextlib.contextmanager
def _open_archive(archive: Path) -> Iterator[tarfile.TarFile]:
    if archive.suffix != ".zst":
        with tarfile.open(archive, "r:*") as tar:
            yield tar
        return
    proc = subprocess.Popen(["zstd", "-q", "-d", "-c", str(archive)], stdout=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
            yield tar
    finally:
        proc.stdout.close()
        proc.wait()


def _safe_parts(name: str, prefix: str) -> tuple[str, ...] | None:
    parts = Path(name).parts
    if parts[:2] != ("sessions", prefix) or ".." in parts or Path(name).is_absolute():
        return None
    return parts[2:]


def _extract_member(tar: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> None:
    if member.isdir():
        target.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
        return
    source = tar.extractfile(member)
    if source is None:
        return
    target.parent.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as out, source:
        shutil.copyfileobj(source, out)


def _refuse_existing(final: Path, session_id: str) -> None:
    if final.exists():
        raise BackupError(f"session {session_id} already exists; refusing to overwrite")


def restore_session(archive: Path, session_id: str, data_dir: Path) -> Path:
    if not is_valid_session_id(session_id):
        raise BackupError(f"invalid session id: {session_id!r}")
    final = data_dir / "sessions" / session_id
    _refuse_existing(final, session_id)
    data_dir.mkdir(mode=PRIVATE_DIR_MODE, parents=True, exist_ok=True)
    (data_dir / "sessions").mkdir(mode=PRIVATE_DIR_MODE, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".restore-{session_id}-", dir=data_dir))
    found = False
    try:
        with _open_archive(archive) as tar:
            for member in tar:
                parts = _safe_parts(member.name, session_id)
                if parts is None or not (member.isdir() or member.isreg()):
                    continue
                found = True
                _extract_member(tar, member, staging.joinpath(*parts))
        if not found:
            raise BackupError(f"session {session_id} not found in {archive.name}")
        _refuse_existing(final, session_id)
        staging.rename(final)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return final


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Back up and restore Buddy sessions")
    parser.add_argument("--data-dir", type=Path, default=None)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create")
    create.add_argument("--backup-dir", type=Path, default=None)
    create.add_argument("--keep", type=int, default=KEEP_DEFAULT)
    create.add_argument("--min-free-gb", type=float, default=MIN_FREE_BYTES / 1024**3)
    restore = sub.add_parser("restore")
    restore.add_argument("archive", type=Path)
    restore.add_argument("session_id")
    return parser


def _run_create(args: argparse.Namespace, data_dir: Path) -> None:
    backup_dir = args.backup_dir or data_dir / "backups"
    path, count = create_backup(
        data_dir,
        backup_dir,
        keep=args.keep,
        min_free_bytes=int(args.min_free_gb * 1024**3),
    )
    if path is None:
        print(f"backup skipped: no sessions directory under {data_dir}")
        return
    pruned = prune_backups(backup_dir, args.keep)
    size = path.stat().st_size
    print(f"backup ok: {path} sessions={count} bytes={size} pruned={pruned}")


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    data_dir = resolve_data_dir(args.data_dir)
    try:
        if args.command == "create":
            _run_create(args, data_dir)
        else:
            restored = restore_session(args.archive, args.session_id, data_dir)
            print(f"restored {args.session_id} to {restored}")
    except BackupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

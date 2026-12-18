import io
import os
import shutil
import stat
import subprocess
import tarfile
import time
from pathlib import Path

import pytest

from voice_agent.ops import backup as backup_mod
from voice_agent.ops.backup import (
    BackupError,
    create_backup,
    list_backups,
    main,
    prune_backups,
    restore_session,
)

pytestmark = pytest.mark.unit

SID_A = "20261210T100000Z-aaaaaa"
SID_B = "20261210T110000Z-bbbbbb"
HAS_ZSTD = shutil.which("zstd") is not None
FORMATS = [False, pytest.param(True, marks=pytest.mark.skipif(not HAS_ZSTD, reason="no zstd"))]


def make_data(root: Path) -> Path:
    data = root / "data"
    for sid, text in ((SID_A, "alpha"), (SID_B, "beta")):
        sdir = data / "sessions" / sid
        sdir.mkdir(parents=True)
        (sdir / "session.json").write_text(f'{{"id": "{sid}", "t": "{text}"}}')
        (sdir / "workspace.json").write_text("{}")
        (sdir / "diagram.png").write_bytes(b"\x89PNG" + text.encode())
    return data


def stamp(n: int) -> time.struct_time:
    return time.gmtime(1_800_000_000 + n)


def plenty(_path: Path) -> int:
    return 10 * 1024**3


def names_in(archive: Path) -> set[str]:
    if archive.suffix == ".zst":
        raw = subprocess.run(["zstd", "-dc", str(archive)], capture_output=True, check=True)
        tar = tarfile.open(fileobj=io.BytesIO(raw.stdout))
    else:
        tar = tarfile.open(archive)
    with tar:
        return {m.name for m in tar.getmembers()}


@pytest.mark.parametrize("zstd", FORMATS)
def test_archive_contains_every_session_file(tmp_path, zstd):
    data = make_data(tmp_path)
    path, count = create_backup(
        data, data / "backups", free_bytes_fn=plenty, use_zstd=zstd, now=stamp(0)
    )
    assert path is not None
    assert count == 2
    assert path.name.endswith(".tar.zst" if zstd else ".tar.gz")
    names = names_in(path)
    for sid in (SID_A, SID_B):
        for fname in ("session.json", "workspace.json", "diagram.png"):
            assert f"sessions/{sid}/{fname}" in names


def test_partial_temp_files_are_excluded(tmp_path):
    data = make_data(tmp_path)
    (data / "sessions" / SID_A / ".workspace.json.abc123.tmp").write_text("half")
    path, _ = create_backup(
        data, data / "backups", free_bytes_fn=plenty, use_zstd=False, now=stamp(0)
    )
    assert path is not None
    assert not any(name.endswith(".tmp") for name in names_in(path))


def test_backup_file_and_dir_are_private(tmp_path):
    data = make_data(tmp_path)
    path, _ = create_backup(
        data, data / "backups", free_bytes_fn=plenty, use_zstd=False, now=stamp(0)
    )
    assert path is not None
    assert stat.S_IMODE(os.stat(path).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(data / "backups").st_mode) == 0o700


def test_retention_keeps_newest_14_and_ignores_other_files(tmp_path):
    data = make_data(tmp_path)
    bdir = data / "backups"
    for n in range(17):
        create_backup(data, bdir, free_bytes_fn=plenty, use_zstd=False, now=stamp(n))
    other = bdir / "notes.txt"
    other.write_text("keep me")
    odd = bdir / "sessions-latest.tar.gz"
    odd.write_text("keep me too")
    pruned = prune_backups(bdir, 14)
    kept = list_backups(bdir)
    assert pruned == 3
    assert len(kept) == 14
    assert kept == sorted(kept)
    assert kept[-1].name == f"sessions-{time.strftime('%Y%m%d-%H%M%S', stamp(16))}.tar.gz"
    assert other.exists()
    assert odd.exists()


def test_failed_write_leaves_no_partial_archive(tmp_path, monkeypatch):
    data = make_data(tmp_path)
    bdir = data / "backups"

    def boom(*_args, **_kwargs):
        raise OSError("disk went away")

    monkeypatch.setattr(backup_mod, "_compress_gzip", boom)
    with pytest.raises(OSError):
        create_backup(data, bdir, free_bytes_fn=plenty, use_zstd=False, now=stamp(0))
    assert list(bdir.iterdir()) == []


def test_archive_appears_atomically_via_rename(tmp_path, monkeypatch):
    data = make_data(tmp_path)
    bdir = data / "backups"
    seen: list[list[str]] = []
    real_replace = os.replace

    def spy(src, dst):
        seen.append(sorted(p.name for p in bdir.iterdir()))
        real_replace(src, dst)

    monkeypatch.setattr(backup_mod.os, "replace", spy)
    path, _ = create_backup(data, bdir, free_bytes_fn=plenty, use_zstd=False, now=stamp(0))
    assert path is not None
    assert len(seen[0]) == 1 and seen[0][0].endswith(".tmp")
    assert [p.name for p in bdir.iterdir()] == [path.name]


def test_low_disk_refuses_and_writes_nothing(tmp_path):
    data = make_data(tmp_path)
    bdir = data / "backups"
    with pytest.raises(BackupError, match="refusing"):
        create_backup(data, bdir, free_bytes_fn=lambda _p: 1024**3, use_zstd=False)
    assert list(bdir.iterdir()) == []


def test_exactly_two_gb_free_is_allowed(tmp_path):
    data = make_data(tmp_path)
    path, _ = create_backup(
        data, data / "backups", free_bytes_fn=lambda _p: 2 * 1024**3, use_zstd=False, now=stamp(0)
    )
    assert path is not None


def test_no_sessions_dir_skips(tmp_path):
    path, count = create_backup(tmp_path / "empty", tmp_path / "b", free_bytes_fn=plenty)
    assert (path, count) == (None, 0)


@pytest.mark.parametrize("zstd", FORMATS)
def test_restore_one_session_into_a_fresh_data_dir(tmp_path, zstd):
    data = make_data(tmp_path)
    path, _ = create_backup(
        data, data / "backups", free_bytes_fn=plenty, use_zstd=zstd, now=stamp(0)
    )
    assert path is not None
    target = tmp_path / "restored"
    restored = restore_session(path, SID_A, target)
    assert restored == target / "sessions" / SID_A
    assert (restored / "session.json").read_text() == (
        data / "sessions" / SID_A / "session.json"
    ).read_text()
    assert (restored / "diagram.png").read_bytes() == b"\x89PNGalpha"
    assert not (target / "sessions" / SID_B).exists()
    assert stat.S_IMODE(os.stat(restored / "session.json").st_mode) == 0o600
    assert stat.S_IMODE(os.stat(restored).st_mode) == 0o700
    assert [p.name for p in target.iterdir()] == ["sessions"]


def test_restore_refuses_to_overwrite_an_existing_session(tmp_path):
    data = make_data(tmp_path)
    path, _ = create_backup(
        data, data / "backups", free_bytes_fn=plenty, use_zstd=False, now=stamp(0)
    )
    assert path is not None
    live = data / "sessions" / SID_A / "session.json"
    live.write_text("edited after backup")
    with pytest.raises(BackupError, match="already exists"):
        restore_session(path, SID_A, data)
    assert live.read_text() == "edited after backup"


def test_restore_unknown_session_and_bad_id(tmp_path):
    data = make_data(tmp_path)
    path, _ = create_backup(
        data, data / "backups", free_bytes_fn=plenty, use_zstd=False, now=stamp(0)
    )
    assert path is not None
    target = tmp_path / "restored"
    with pytest.raises(BackupError, match="not found"):
        restore_session(path, "20250101T000000Z-zzzzzz", target)
    assert not (target / "sessions" / "20250101T000000Z-zzzzzz").exists()
    assert [p.name for p in (target).iterdir()] == ["sessions"]
    for bad in ("../x", SID_A + "/..", ""):
        with pytest.raises(BackupError, match="invalid"):
            restore_session(path, bad, target)


def test_restore_rejects_path_traversal_members(tmp_path):
    evil = tmp_path / "evil.tar.gz"
    payload = tmp_path / "payload.txt"
    payload.write_text("pwned")
    with tarfile.open(evil, "w:gz") as tar:
        tar.add(payload, arcname=f"sessions/{SID_A}/../../escape.txt")
        tar.add(payload, arcname=f"sessions/{SID_A}/session.json")
    target = tmp_path / "restored"
    restore_session(evil, SID_A, target)
    assert not (tmp_path / "escape.txt").exists()
    assert not (target / "escape.txt").exists()
    assert (target / "sessions" / SID_A / "session.json").read_text() == "pwned"


def test_cli_create_prints_one_summary_line_and_restore_roundtrip(tmp_path, capsys):
    data = make_data(tmp_path)
    assert main(["--data-dir", str(data), "create", "--min-free-gb", "0"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("backup ok:")
    assert "sessions=2" in lines[0]
    archive = list_backups(data / "backups")[0]
    other = tmp_path / "other"
    assert main(["--data-dir", str(other), "restore", str(archive), SID_B]) == 0
    assert (other / "sessions" / SID_B / "session.json").is_file()
    assert main(["--data-dir", str(other), "restore", str(archive), SID_B]) == 2


def test_cli_low_disk_exit_code(tmp_path, capsys):
    data = make_data(tmp_path)
    assert main(["--data-dir", str(data), "create", "--min-free-gb", "100000000"]) == 2
    assert "refusing" in capsys.readouterr().err

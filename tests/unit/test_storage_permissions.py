import os
import stat

import pytest

from voice_agent.app_main import build_fake_models, create_server_app
from voice_agent.storage import PNG_SIGNATURE, SessionStore, generate_session_id

pytestmark = pytest.mark.unit


def mode_of(path) -> int:
    return stat.S_IMODE(os.stat(path).st_mode)


def make_session(store: SessionStore) -> str:
    session_id = generate_session_id()
    store.save_session(
        {
            "schema_version": 1,
            "id": session_id,
            "mode": "system_design",
            "started_at": "2026-12-10T10:00:00Z",
            "status": "ended",
            "transcript": [],
        }
    )
    return session_id


def test_new_data_dir_and_session_files_are_private(tmp_path):
    old_umask = os.umask(0)
    try:
        store = SessionStore(tmp_path / "data")
        session_id = make_session(store)
        store.save_workspace(session_id, notes="n", diagram=None, diagram_png=PNG_SIGNATURE + b"x")
    finally:
        os.umask(old_umask)
    sdir = store.sessions_dir / session_id
    assert mode_of(store.data_dir) == 0o700
    assert mode_of(store.sessions_dir) == 0o700
    assert mode_of(sdir) == 0o700
    for name in ("session.json", "workspace.json", "diagram.png"):
        assert mode_of(sdir / name) == 0o600


def test_writing_to_a_loose_session_dir_tightens_it(tmp_path):
    store = SessionStore(tmp_path / "data")
    session_id = make_session(store)
    sdir = store.sessions_dir / session_id
    sdir.chmod(0o755)
    store.save_workspace(session_id, notes="n", diagram=None)
    assert mode_of(sdir) == 0o700


def test_secure_permissions_tightens_existing_dirs(tmp_path):
    store = SessionStore(tmp_path / "data")
    session_id = make_session(store)
    sdir = store.sessions_dir / session_id
    for directory in (store.data_dir, store.sessions_dir, sdir):
        directory.chmod(0o755)
    store.secure_permissions()
    for directory in (store.data_dir, store.sessions_dir, sdir):
        assert mode_of(directory) == 0o700


def test_secure_permissions_on_missing_data_dir_is_a_noop(tmp_path):
    store = SessionStore(tmp_path / "missing")
    store.secure_permissions()
    assert not store.data_dir.exists()


async def test_server_startup_tightens_existing_session_dirs(tmp_path):
    store = SessionStore(tmp_path / "data")
    session_id = make_session(store)
    sdir = store.sessions_dir / session_id
    sdir.chmod(0o755)
    app = create_server_app(
        models_factory=lambda: build_fake_models(warm_up_tokens=0),
        data_dir=tmp_path / "data",
        latency_log_path=tmp_path / "turns.jsonl",
        low_power_checker=lambda: False,
        web_dist_dir=None,
    )
    async with app.router.lifespan_context(app):
        pass
    assert mode_of(sdir) == 0o700

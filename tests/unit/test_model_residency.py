import asyncio
import json
import stat
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from voice_agent.analysis.coordinator import AnalysisCoordinator
from voice_agent.app_main import ModelBundle, create_server_app, parse_args
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.chat_api import ChatCoordinator
from voice_agent.http.middleware import SESSION_COOKIE_NAME
from voice_agent.http.ws_helpers import CLOSE_WARMING_UP
from voice_agent.models.devfakes import (
    DevFakeFinalSTT,
    DevFakeLLM,
    DevFakeStreamingSTT,
    DevFakeTTS,
    EnergyVAD,
)
from voice_agent.models.residency import ModelResidency, ResidencyConflictError
from voice_agent.storage.sessions import SessionStore, generate_session_id, utc_iso
from voice_agent.storage.settings import (
    IDLE_UNLOAD_ENV,
    START_UNLOADED_ENV,
    is_start_unloaded_env,
    load_idle_unload_s,
    load_settings,
    read_idle_unload_default_s,
    save_idle_unload_s,
    settings_path,
)

HOST = "127.0.0.1:8765"
ORIGIN = f"http://{HOST}"
BASE_URL = ORIGIN


class _FakeBundle:
    def __init__(self, worker: GpuWorker | None = None) -> None:
        self.closed = False
        self.worker = worker
        self.vad = EnergyVAD()
        self.streaming_stt = DevFakeStreamingSTT(worker) if worker else None
        self.final_stt = DevFakeFinalSTT(worker) if worker else None
        self.llm = DevFakeLLM(worker) if worker else None
        self.tts = DevFakeTTS(worker) if worker else None

    def close(self) -> None:
        self.closed = True
        if self.worker is not None:
            self.worker.close()


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _auth_headers(token: str = "tok") -> dict[str, str]:
    return {
        "Host": HOST,
        "Origin": ORIGIN,
        "Cookie": f"{SESSION_COOKIE_NAME}={token}",
    }


def _make_fake_bundle_factory():
    created: list[ModelBundle] = []

    async def factory() -> ModelBundle:
        worker = GpuWorker()
        bundle = ModelBundle(
            worker=worker,
            vad=EnergyVAD(),
            streaming_stt=DevFakeStreamingSTT(worker),
            final_stt=DevFakeFinalSTT(worker),
            llm=DevFakeLLM(worker),
            tts=DevFakeTTS(worker),
        )
        created.append(bundle)
        return bundle

    return factory, created


async def test_residency_state_machine_idempotence_and_single_flight():
    gate = asyncio.Event()
    loads = 0
    freed = 0
    bundles: list[_FakeBundle] = []
    ready_events: list[tuple[bool, str]] = []
    current: list[Any] = [None]

    async def factory() -> _FakeBundle:
        nonlocal loads
        loads += 1
        await gate.wait()
        b = _FakeBundle()
        bundles.append(b)
        return b

    def free_mem() -> None:
        nonlocal freed
        freed += 1

    res = ModelResidency(
        models_factory=factory,
        set_models=lambda b: current.__setitem__(0, b),
        set_ready=lambda ok, reason: ready_events.append((ok, reason)),
        available_memory_gb_fn=lambda: 40.0,
        mlx_memory_fn=lambda: (22 * 1024**3, 0),
        free_memory_fn=free_mem,
    )

    assert res.state == "unloaded"
    assert res.footprint_gb() == 0.0

    s1 = await res.request_load()
    s2 = await res.request_load()
    assert s1["state"] == "loading"
    assert s2["state"] == "loading"
    gate.set()
    assert await res.wait_load() is True
    assert loads == 1
    assert res.state == "loaded"
    assert res.load_count == 1
    assert res.footprint_gb() == 22.0
    assert current[0] is bundles[0]

    again = await res.request_load()
    assert again["state"] == "loaded"
    assert loads == 1

    u1 = await res.unload()
    u2 = await res.unload()
    assert u1["state"] == "unloaded"
    assert u2["state"] == "unloaded"
    assert res.unload_count == 1
    assert bundles[0].closed is True
    assert current[0] is None
    assert freed == 1
    assert "models_loading" in [r for _, r in ready_events]
    assert "models_unloading" in [r for _, r in ready_events]
    assert ready_events[-1] == (False, "models_unloaded")


async def test_residency_concurrent_load_unload_and_vision_job():
    gate = asyncio.Event()
    loads = 0
    current: list[Any] = [None]

    async def factory() -> _FakeBundle:
        nonlocal loads
        loads += 1
        await gate.wait()
        return _FakeBundle()

    res = ModelResidency(
        models_factory=factory,
        set_models=lambda b: current.__setitem__(0, b),
        set_ready=lambda _ok, _r: None,
        available_memory_gb_fn=lambda: 40.0,
        free_memory_fn=lambda: None,
    )

    await res.request_load()
    unload_task = asyncio.create_task(res.unload())
    await asyncio.sleep(0.02)
    gate.set()
    await unload_task
    assert res.state == "unloaded"
    assert loads == 1

    assert await res.load_now(force=True) is True
    assert res.state == "loaded"
    await res.unload_for_job()
    assert res.state == "unloaded"
    assert current[0] is None
    assert await res.rebuild_after_job() is True
    assert res.state == "loaded"
    assert current[0] is not None


async def test_residency_idle_timer_with_fake_clock():
    clock = _FakeClock(1000.0)
    live_session = [False]
    job_running = [False]
    chat_busy = [False]
    current: list[Any] = [None]

    async def factory() -> _FakeBundle:
        return _FakeBundle()

    res = ModelResidency(
        models_factory=factory,
        set_models=lambda b: current.__setitem__(0, b),
        set_ready=lambda _ok, _r: None,
        has_live_session=lambda: live_session[0],
        is_job_running=lambda: job_running[0],
        is_chat_busy=lambda: chat_busy[0],
        available_memory_gb_fn=lambda: 40.0,
        free_memory_fn=lambda: None,
        idle_unload_s=300,
        idle_unload_default_s=900,
        clock=clock,
    )
    assert await res.load_now(force=True) is True
    assert res.unload_in_s() == 300.0

    clock.advance(299.0)
    assert await res.check_idle() is False
    assert res.state == "loaded"
    assert res.unload_in_s() == 1.0

    res.record_activity()
    assert res.unload_in_s() == 300.0

    clock.advance(299.0)
    live_session[0] = True
    assert res.unload_in_s() is None
    assert await res.check_idle() is False
    assert res.state == "loaded"
    live_session[0] = False

    clock.advance(299.0)
    assert await res.check_idle() is False
    assert res.state == "loaded"

    job_running[0] = True
    clock.advance(500.0)
    assert await res.check_idle() is False
    assert res.state == "loaded"
    job_running[0] = False

    chat_busy[0] = True
    clock.advance(500.0)
    assert await res.check_idle() is False
    assert res.state == "loaded"
    chat_busy[0] = False

    clock.advance(300.0)
    assert await res.check_idle() is True
    assert res.state == "unloaded"
    assert res.unload_in_s() is None

    res.set_idle_unload_s(0)
    assert await res.load_now(force=True) is True
    assert res.unload_in_s() is None
    clock.advance(100000.0)
    assert await res.check_idle() is False
    assert res.state == "loaded"


async def test_residency_refusals_and_memory_guard_and_load_failure():
    live = [True]
    job = [False]
    avail = [12.5]
    fail = [False]

    async def factory() -> _FakeBundle:
        if fail[0]:
            raise RuntimeError("boom weight missing")
        return _FakeBundle()

    res = ModelResidency(
        models_factory=factory,
        set_models=lambda _b: None,
        set_ready=lambda _ok, _r: None,
        has_live_session=lambda: live[0],
        is_job_running=lambda: job[0],
        available_memory_gb_fn=lambda: avail[0],
        free_memory_fn=lambda: None,
    )

    with pytest.raises(ResidencyConflictError) as exc_mem:
        await res.request_load(force=False)
    assert exc_mem.value.code == "insufficient_memory"
    assert exc_mem.value.details["available_gb"] == 12.5
    assert exc_mem.value.details["required_gb"] == 24.0
    assert res.state == "unloaded"

    await res.request_load(force=True)
    assert await res.wait_load() is True
    assert res.state == "loaded"

    with pytest.raises(ResidencyConflictError) as exc_sess:
        await res.unload()
    assert exc_sess.value.code == "session_active"

    live[0] = False
    job[0] = True
    with pytest.raises(ResidencyConflictError) as exc_job:
        await res.unload()
    assert exc_job.value.code == "job_running"

    job[0] = False
    await res.unload()
    assert res.state == "unloaded"

    avail[0] = 32.0
    fail[0] = True
    await res.request_load()
    assert await res.wait_load() is False
    assert res.state == "unloaded"
    assert res.last_error == "boom weight missing"


def test_settings_persistence_permissions_validation_and_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.delenv(IDLE_UNLOAD_ENV, raising=False)
    assert read_idle_unload_default_s() == 900
    monkeypatch.setenv(IDLE_UNLOAD_ENV, "1800")
    assert read_idle_unload_default_s() == 1800
    monkeypatch.setenv(IDLE_UNLOAD_ENV, "bad")
    assert read_idle_unload_default_s() == 900

    monkeypatch.delenv(START_UNLOADED_ENV, raising=False)
    assert is_start_unloaded_env() is False
    monkeypatch.setenv(START_UNLOADED_ENV, "1")
    assert is_start_unloaded_env() is True

    path = settings_path(tmp_path)
    path.write_text(json.dumps({"other_key": "keep_me"}), encoding="utf-8")
    save_idle_unload_s(tmp_path, 300)
    mode = stat.S_IMODE(path.stat().st_mode)
    assert mode == 0o600
    loaded = load_settings(tmp_path)
    assert loaded == {"other_key": "keep_me", "idle_unload_s": 300}
    assert load_idle_unload_s(tmp_path, 900) == 300

    for bad in (-1, 120, 999, True, False, "300"):
        with pytest.raises(ValueError):
            save_idle_unload_s(tmp_path, bad)  # type: ignore[arg-type]

    assert parse_args(["--start-unloaded"]).start_unloaded is True
    assert parse_args([]).start_unloaded is False


def _save_ended_session(
    store: SessionStore, *, title: str, transcript: list[dict[str, Any]] | None = None
) -> str:
    sid = generate_session_id()
    now = utc_iso()
    store.save_session(
        {
            "id": sid,
            "mode": "system_design",
            "title": title,
            "topic": title,
            "started_at": now,
            "ended_at": now,
            "active_duration_ms": 5000,
            "status": "ended",
            "transcript": transcript or [],
        }
    )
    return sid


def test_http_models_routes_auth_validation_and_readiness_refusals(tmp_path: Path):
    factory, _created = _make_fake_bundle_factory()
    avail = [40.0]
    app = create_server_app(
        models_factory=factory,
        latency_log_path=tmp_path / "turns.jsonl",
        low_power_checker=lambda: False,
        data_dir=tmp_path / "data",
        session_token="tok",
        start_unloaded=True,
        available_memory_gb_fn=lambda: avail[0],
        preview_dir=None,
    )
    store: SessionStore = app.state.session_store
    sid = _save_ended_session(store, title="Cache design")

    with TestClient(app, base_url=BASE_URL) as client:
        assert client.get("/api/models", headers={"Host": HOST}).status_code == 403
        assert (
            client.post("/api/models/load", headers={"Host": HOST, "Origin": ORIGIN}).status_code
            == 403
        )
        assert (
            client.post("/api/models/unload", headers={"Host": HOST, "Origin": ORIGIN}).status_code
            == 403
        )
        assert (
            client.put(
                "/api/models/settings",
                headers={"Host": HOST, "Origin": ORIGIN},
                json={"idle_unload_s": 300},
            ).status_code
            == 403
        )

        health = client.get("/health", headers={"Host": HOST})
        assert health.status_code == 503
        assert health.json() == {
            "status": "warming_up",
            "ready": False,
            "models": "unloaded",
            "reason": "models_unloaded",
        }

        status = client.get("/api/models", headers=_auth_headers())
        assert status.status_code == 200
        body = status.json()
        assert body["state"] == "unloaded"
        assert body["unload_in_s"] is None
        assert body["footprint_gb"] == 0.0

        with pytest.raises(WebSocketDisconnect) as ws_exc:
            with client.websocket_connect("/ws", headers=_auth_headers()) as ws:
                ws.receive_text()
        assert ws_exc.value.code == CLOSE_WARMING_UP
        assert ws_exc.value.reason == "models_unloaded"

        r_chat = client.post(
            f"/api/sessions/{sid}/chat", headers=_auth_headers(), json={"message": "hello"}
        )
        assert r_chat.status_code == 503
        assert r_chat.json()["code"] == "models_unloaded"

        r_topic = client.post(
            "/api/topics/generate", headers=_auth_headers(), json={"mode": "system_design"}
        )
        assert r_topic.status_code == 503
        assert r_topic.json()["code"] == "models_unloaded"

        r_prev = client.post("/api/personas/neutral/preview", headers=_auth_headers())
        assert r_prev.status_code == 503
        assert r_prev.json()["code"] == "models_unloaded"

        r_score = client.post(f"/api/sessions/{sid}/scorecard/retry", headers=_auth_headers())
        assert r_score.status_code == 503
        assert r_score.json()["code"] == "models_unloaded"

        for bad_body in (
            b"{bad",
            b"[]",
            b'{"idle_unload_s": 123}',
            b'{"idle_unload_s": true}',
            b"{}",
        ):
            r_bad = client.put("/api/models/settings", headers=_auth_headers(), content=bad_body)
            assert 400 <= r_bad.status_code < 500

        for bad_load in (b"{bad", b"[]", b'{"force": "yes"}'):
            r_bad_load = client.post("/api/models/load", headers=_auth_headers(), content=bad_load)
            assert 400 <= r_bad_load.status_code < 500

        r_set = client.put(
            "/api/models/settings", headers=_auth_headers(), json={"idle_unload_s": 1800}
        )
        assert r_set.status_code == 200
        assert r_set.json()["idle_unload_s"] == 1800
        assert load_settings(tmp_path / "data")["idle_unload_s"] == 1800

        avail[0] = 10.0
        r_oom = client.post("/api/models/load", headers=_auth_headers())
        assert r_oom.status_code == 409
        assert r_oom.json()["code"] == "insufficient_memory"
        assert r_oom.json()["available_gb"] == 10.0
        assert r_oom.json()["required_gb"] == 24.0

        r_force = client.post("/api/models/load", headers=_auth_headers(), json={"force": True})
        assert r_force.status_code in (200, 202)

        for _ in range(50):
            h = client.get("/health", headers={"Host": HOST})
            if h.status_code == 200:
                break
        assert client.get("/health", headers={"Host": HOST}).json() == {
            "status": "ready",
            "ready": True,
            "models": "loaded",
        }

        r_unload = client.post("/api/models/unload", headers=_auth_headers())
        assert r_unload.status_code == 200
        assert r_unload.json()["state"] == "unloaded"


async def test_queued_scoring_job_waits_while_unloaded_and_runs_after_load(tmp_path: Path):
    store = SessionStore(tmp_path / "data")
    sid = _save_ended_session(
        store,
        title="Queue wait test",
        transcript=[
            {
                "speaker": "user",
                "text": (
                    "Let us design a distributed cache with consistent hashing, read-through "
                    "and write-around policies, LRU eviction per shard, bounded TTLs, and "
                    "explicit failover so traffic stays fast under load."
                ),
                "status": "final",
                "turn_id": 1,
                "at_ms": 1000,
            },
            {
                "speaker": "agent",
                "text": "How do you handle hot keys?",
                "status": "final",
                "turn_id": 2,
                "at_ms": 2000,
            },
            {
                "speaker": "user",
                "text": (
                    "We can replicate hot keys across nodes, add a small local L1 cache "
                    "with short jittered expiry, and coalesce concurrent cache misses using "
                    "singleflight deduplication before hitting the database."
                ),
                "status": "final",
                "turn_id": 3,
                "at_ms": 3000,
            },
        ],
    )

    worker = GpuWorker()
    current: list[Any] = [None]
    chat_coord = ChatCoordinator()
    coord_holder: list[AnalysisCoordinator] = []

    class _ScoringFakeLLM(DevFakeLLM):
        async def chat_stream(self, messages, **kwargs):
            from voice_agent.models.protocols import ChatDelta

            payload = {
                "axes": [
                    {
                        "id": "requirements",
                        "covered": True,
                        "score": 4,
                        "summary": "Good.",
                        "evidence": [{"turn": 1, "quote": "distributed cache"}],
                        "gap": "Add SLAs.",
                    },
                    {
                        "id": "capacity",
                        "covered": False,
                        "score": None,
                        "summary": "Not covered.",
                        "evidence": [],
                        "gap": "Estimate QPS.",
                    },
                    {
                        "id": "api_data",
                        "covered": False,
                        "score": None,
                        "summary": "Not covered.",
                        "evidence": [],
                        "gap": "Define API.",
                    },
                    {
                        "id": "scaling",
                        "covered": True,
                        "score": 4,
                        "summary": "Solid.",
                        "evidence": [{"turn": 3, "quote": "replicate hot keys"}],
                        "gap": "Add failover.",
                    },
                    {
                        "id": "tradeoffs",
                        "covered": False,
                        "score": None,
                        "summary": "Not covered.",
                        "evidence": [],
                        "gap": "Compare consistency.",
                    },
                    {
                        "id": "communication",
                        "covered": True,
                        "score": 4,
                        "summary": "Clear.",
                        "evidence": [{"turn": 1, "quote": "consistent hashing"}],
                        "gap": "Be concise.",
                    },
                ],
                "overall": {"bar": "meets", "summary": "Solid start."},
                "drills": [
                    {
                        "axis": "capacity",
                        "title": "Back of envelope",
                        "task": "Estimate QPS",
                        "minutes": 5,
                        "success": "Numbers stated",
                    },
                    {
                        "axis": "api_data",
                        "title": "API contract",
                        "task": "Define endpoints",
                        "minutes": 5,
                        "success": "Schema written",
                    },
                    {
                        "axis": "tradeoffs",
                        "title": "Consistency",
                        "task": "Compare models",
                        "minutes": 5,
                        "success": "Tradeoffs listed",
                    },
                ],
            }
            yield ChatDelta(kind="answer", text=json.dumps(payload))

    async def factory() -> _FakeBundle:
        b = _FakeBundle(worker)
        b.llm = _ScoringFakeLLM(worker)
        return b

    res = ModelResidency(
        models_factory=factory,
        set_models=lambda b: current.__setitem__(0, b),
        set_ready=lambda _ok, _r: None,
        on_loaded=lambda: coord_holder[0].notify_idle() if coord_holder else None,
        available_memory_gb_fn=lambda: 40.0,
        free_memory_fn=lambda: None,
    )
    coord = AnalysisCoordinator(
        store=store,
        chat_coordinator=chat_coord,
        has_live_session=lambda: False,
        get_models=lambda: current[0],
        set_models=lambda b: current.__setitem__(0, b),
        set_ready=lambda _ok, _r: None,
        rebuild_models=factory,
        analyzer_factory=factory,  # type: ignore[arg-type]
        idle_poll_s=0.02,
        residency=res,
    )
    coord_holder.append(coord)
    try:
        assert res.state == "unloaded"
        await coord.on_session_ended(sid)
        await asyncio.sleep(0.08)
        rec_before = store.get_session(sid)
        assert rec_before is not None
        assert rec_before["scorecard"]["status"] == "pending"
        assert res.state == "unloaded"
        assert res.load_count == 0

        assert await res.load_now(force=True) is True
        await coord.wait_idle(timeout_s=5.0)
        rec_after = store.get_session(sid)
        assert rec_after is not None
        assert rec_after["scorecard"]["status"] == "done"
    finally:
        await coord.shutdown()
        await res.shutdown()
        worker.close()


def test_put_settings_updates_last_activity_at(tmp_path: Path):
    factory, _created = _make_fake_bundle_factory()
    app = create_server_app(
        models_factory=factory,
        latency_log_path=tmp_path / "turns.jsonl",
        low_power_checker=lambda: False,
        data_dir=tmp_path / "data",
        session_token="tok",
        start_unloaded=False,
        available_memory_gb_fn=lambda: 40.0,
    )
    with TestClient(app, base_url=BASE_URL) as client:
        client.cookies.set("va_session", "tok")
        res = app.state.model_residency
        res._last_activity_at = "2020-01-01T00:00:00Z"
        before = client.get("/api/models", headers={"Host": HOST}).json()
        assert before["last_activity_at"] == "2020-01-01T00:00:00Z"

        put_resp = client.put(
            "/api/models/settings",
            headers={"Host": HOST, "Origin": ORIGIN},
            json={"idle_unload_s": 300},
        )
        assert put_resp.status_code == 200
        after = put_resp.json()
        assert after["idle_unload_s"] == 300
        assert after["last_activity_at"] != "2020-01-01T00:00:00Z"
        assert after["last_activity_at"] is not None


async def test_analysis_running_lifecycle_and_load_409_on_success_and_failure(tmp_path: Path):
    store = SessionStore(tmp_path / "data")
    sid = _save_ended_session(store, title="Diagram test")
    png_path = tmp_path / "data" / "sessions" / sid / "diagram.png"
    png_path.write_bytes(
        b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01"
        b"\x08\x02\x00\x00\x00\x90wS\xde\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0"
        b"\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
    )

    chat_coord = ChatCoordinator()
    current: list[Any] = [None]
    ready_state: list[tuple[bool, str]] = [(False, "unloaded")]
    vlm_started = asyncio.Event()
    vlm_release = asyncio.Event()
    should_fail = [False]

    class _FakeVlm:
        async def analyse(self, *_args: Any, **_kwargs: Any) -> str:
            vlm_started.set()
            await vlm_release.wait()
            if should_fail[0]:
                raise RuntimeError("vlm boom")
            return "Clean diagram."

        def close(self) -> None:
            pass

    async def factory() -> _FakeBundle:
        return _FakeBundle()

    async def vlm_factory() -> _FakeVlm:
        return _FakeVlm()

    coord_holder: list[AnalysisCoordinator] = []
    res = ModelResidency(
        models_factory=factory,
        set_models=lambda b: current.__setitem__(0, b),
        set_ready=lambda ok, r: ready_state.__setitem__(0, (ok, r)),
        is_job_running=lambda: coord_holder[0].is_busy() if coord_holder else False,
        available_memory_gb_fn=lambda: 40.0,
        free_memory_fn=lambda: None,
    )
    coord = AnalysisCoordinator(
        store=store,
        chat_coordinator=chat_coord,
        has_live_session=lambda: False,
        get_models=lambda: current[0],
        set_models=lambda b: current.__setitem__(0, b),
        set_ready=lambda ok, r: ready_state.__setitem__(0, (ok, r)),
        rebuild_models=factory,
        analyzer_factory=vlm_factory,  # type: ignore[arg-type]
        get_available_memory_gb_fn=lambda: 40.0,
        idle_poll_s=0.01,
        residency=res,
    )
    coord_holder.append(coord)

    try:
        assert await res.load_now(force=True) is True
        assert res.status()["busy_reason"] is None

        await coord.enqueue_retry(sid, kind="diagram")
        await asyncio.wait_for(vlm_started.wait(), timeout=5.0)

        mid = res.status()
        assert mid["state"] == "unloaded"
        assert mid["busy_reason"] == "analysis_running"

        with pytest.raises(ResidencyConflictError) as exc_load:
            await res.request_load(force=True)
        assert exc_load.value.code == "job_running"
        assert "image analysis" in exc_load.value.message.lower()

        with pytest.raises(ResidencyConflictError) as exc_unload:
            await res.unload(check_busy=True)
        assert exc_unload.value.code == "job_running"

        vlm_release.set()
        await coord.wait_idle(timeout_s=5.0)
        after = res.status()
        assert after["state"] == "loaded"
        assert after["busy_reason"] is None

        vlm_started.clear()
        vlm_release.clear()
        should_fail[0] = True
        await coord.enqueue_retry(sid, kind="diagram")
        await asyncio.wait_for(vlm_started.wait(), timeout=5.0)
        assert res.status()["busy_reason"] == "analysis_running"

        vlm_release.set()
        await coord.wait_idle(timeout_s=5.0)
        after_fail = res.status()
        assert after_fail["state"] == "loaded"
        assert after_fail["busy_reason"] is None
    finally:
        await coord.shutdown()
        await res.shutdown()


def test_http_health_and_load_409_during_analysis_running(tmp_path: Path):
    factory, _created = _make_fake_bundle_factory()
    app = create_server_app(
        models_factory=factory,
        latency_log_path=tmp_path / "turns.jsonl",
        low_power_checker=lambda: False,
        data_dir=tmp_path / "data",
        session_token="tok",
        start_unloaded=False,
        available_memory_gb_fn=lambda: 40.0,
    )
    with TestClient(app, base_url=BASE_URL) as client:
        client.cookies.set("va_session", "tok")
        res = app.state.model_residency
        res.begin_analysis()
        app.state.ready = False
        app.state.ready_reason = "analyzing"
        try:
            health = client.get("/health", headers={"Host": HOST})
            assert health.status_code == 503
            hbody = health.json()
            assert hbody["busy_reason"] == "analysis_running"
            assert hbody["reason"] == "analyzing_diagram"

            mbody = client.get("/api/models", headers={"Host": HOST}).json()
            assert mbody["busy_reason"] == "analysis_running"

            load_resp = client.post(
                "/api/models/load",
                headers={"Host": HOST, "Origin": ORIGIN},
                json={},
            )
            assert load_resp.status_code == 409
            lbody = load_resp.json()
            assert lbody["code"] == "job_running"
            assert "image analysis" in lbody["message"].lower()
        finally:
            res.end_analysis()
            app.state.ready = True
            app.state.ready_reason = "ready"

        h_done = client.get("/health", headers={"Host": HOST})
        assert h_done.status_code == 200
        assert "busy_reason" not in h_done.json()

import asyncio
import base64
import io
import json
import threading
import time
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from voice_agent.analysis.coordinator import AnalysisCoordinator
from voice_agent.app_main import ModelBundle, create_server_app
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.chat_api import ChatCoordinator
from voice_agent.http.middleware import DEFAULT_PORT, SESSION_COOKIE_NAME
from voice_agent.models.fake_vlm import FakeDiagramAnalyzer
from voice_agent.models.fakes import FakeFinalSTT, FakeLLM, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.storage.sessions import (
    SCHEMA_VERSION,
    SessionStore,
    default_diagram_analysis,
    generate_session_id,
    utc_iso,
)

HOST = f"127.0.0.1:{DEFAULT_PORT}"
ORIGIN = f"http://{HOST}"
TOKEN = "analysis-test-token"


def _make_png(width: int = 320, height: int = 240) -> bytes:
    img = Image.new("RGB", (width, height), (255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _headers(with_cookie: bool = True, origin: str | None = ORIGIN) -> dict[str, str]:
    out = {"Host": HOST}
    if origin is not None:
        out["Origin"] = origin
    if with_cookie:
        out["Cookie"] = f"{SESSION_COOKIE_NAME}={TOKEN}"
    return out


class _TrackedBundle(ModelBundle):
    def __init__(self, events: list[str], label: str) -> None:
        worker = GpuWorker(name=f"live-{label}")
        super().__init__(
            worker=worker,
            vad=FakeVAD(),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=FakeLLM(worker, responses=["Welcome to the system design interview."]),
            tts=FakeTTS(worker),
        )
        self._events = events
        self._label = label
        self.closed = False

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._events.append(f"live.close:{self._label}")
        super().close()


def _seed_ended_session(
    store: SessionStore,
    *,
    notes: str = "## High level design\n- Redis cache",
    png: bytes | None = None,
    status: str = "ended",
    analysis: dict[str, Any] | None = None,
) -> str:
    sid = generate_session_id()
    store.save_session(
        {
            "schema_version": SCHEMA_VERSION,
            "id": sid,
            "mode": "system_design",
            "title": "Design a URL shortener",
            "topic": "Design a URL shortener",
            "started_at": utc_iso(),
            "ended_at": utc_iso() if status == "ended" else None,
            "active_duration_ms": 120000,
            "status": status,
            "turns": 2,
            "transcript": [
                {
                    "speaker": "agent",
                    "text": "How would you design a URL shortener?",
                    "status": "final",
                    "turn_id": 1,
                    "played_ms": 1000,
                    "at_ms": 1000,
                },
                {
                    "speaker": "user",
                    "text": "I would place Redis in front of PostgreSQL.",
                    "status": "final",
                    "turn_id": 1,
                    "played_ms": None,
                    "at_ms": 5000,
                },
            ],
            "diagram_analysis": analysis or default_diagram_analysis(),
        }
    )
    store.save_workspace(sid, notes=notes, diagram=None, diagram_png=png)
    return sid


def _wait_until(predicate, *, timeout_s: float = 5.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition not met before timeout")


async def test_coordinator_sequence_order_downscale_and_prompt_proof(tmp_path: Path):
    store = SessionStore(tmp_path / "data")
    chat = ChatCoordinator()
    events: list[str] = []
    ready_history: list[tuple[bool, str]] = []
    bundles: list[_TrackedBundle] = []
    analyzers: list[FakeDiagramAnalyzer] = []

    async def build_live() -> _TrackedBundle:
        idx = len(bundles) + 1
        events.append(f"live.build:{idx}")
        b = _TrackedBundle(events, str(idx))
        bundles.append(b)
        return b

    async def build_vlm() -> FakeDiagramAnalyzer:
        a = FakeDiagramAnalyzer(events=events)
        analyzers.append(a)
        return a

    current_models: list[Any] = [await build_live()]
    ready_state = [True]

    def set_ready(val: bool, reason: str) -> None:
        ready_state[0] = val
        ready_history.append((val, reason))
        events.append(f"ready:{val}:{reason}")

    coord = AnalysisCoordinator(
        store=store,
        chat_coordinator=chat,
        has_live_session=lambda: False,
        get_models=lambda: current_models[0],
        set_models=lambda m: current_models.__setitem__(0, m),
        set_ready=set_ready,
        rebuild_models=build_live,
        analyzer_factory=build_vlm,
        get_available_memory_gb_fn=lambda: 16.0,
    )

    large_png = _make_png(2048, 1024)
    sid_large = _seed_ended_session(store, png=large_png)
    small_png = _make_png(320, 240)
    sid_small = _seed_ended_session(store, notes="", png=small_png)

    assert await coord.on_session_ended(sid_large) is True
    assert await coord.on_session_ended(sid_small) is True
    await coord.wait_idle(timeout_s=5.0)

    try:
        idx_close = events.index("live.close:1")
        idx_load = events.index("analyzer.load")
        idx_vlm_close = events.index("analyzer.close")
        idx_rebuild = events.index("live.build:2")
        assert idx_close < idx_load < idx_vlm_close < idx_rebuild
        assert ready_state[0] is True
        assert (False, "analyzing") in ready_history
        assert ready_history[-1] == (True, "ready")

        with Image.open(io.BytesIO(analyzers[0].calls[0]["image_png"])) as img0:
            assert img0.size == (1024, 512)
        with Image.open(io.BytesIO(analyzers[1].calls[0]["image_png"])) as img1:
            assert img1.size == (320, 240)

        rec_large = store.get_session(sid_large)
        assert rec_large is not None
        assert rec_large["diagram_analysis"]["status"] == "done"
        text_large = rec_large["diagram_analysis"]["text"]
        assert "Redis cache" in text_large
        assert "URL shortener" in text_large

        rec_small = store.get_session(sid_small)
        assert rec_small is not None
        assert rec_small["diagram_analysis"]["status"] == "done"
        assert "No notes were written during this session." in analyzers[1].calls[0]["context"]
    finally:
        await coord.shutdown()
        if current_models[0] is not None:
            current_models[0].close()


async def test_coordinator_no_png_and_in_progress_not_triggered(tmp_path: Path):
    store = SessionStore(tmp_path / "data")
    events: list[str] = []
    live = _TrackedBundle(events, "1")
    current: list[Any] = [live]

    async def fail_rebuild() -> Any:
        events.append("unexpected.rebuild")
        raise AssertionError("should not rebuild")

    async def fail_vlm() -> FakeDiagramAnalyzer:
        events.append("unexpected.vlm")
        raise AssertionError("should not load vlm")

    coord = AnalysisCoordinator(
        store=store,
        chat_coordinator=ChatCoordinator(),
        has_live_session=lambda: False,
        get_models=lambda: current[0],
        set_models=lambda m: current.__setitem__(0, m),
        set_ready=lambda v, r: events.append(f"ready:{v}:{r}"),
        rebuild_models=fail_rebuild,
        analyzer_factory=fail_vlm,
    )
    sid_no_png = _seed_ended_session(store, png=None)
    sid_live = _seed_ended_session(store, png=_make_png(), status="in_progress")

    assert await coord.on_session_ended(sid_no_png) is True
    await coord.wait_idle(timeout_s=5.0)
    assert await coord.on_session_ended(sid_live) is False
    assert "unexpected.vlm" not in events
    assert "unexpected.rebuild" not in events
    assert not live.closed
    rec = store.get_session(sid_no_png)
    assert rec is not None
    assert rec["diagram_analysis"] == {"status": "none"}
    assert rec["scorecard"]["status"] == "skipped"
    await coord.shutdown()
    live.close()


async def test_coordinator_rebuilds_after_load_error_analyse_error_memory_timeout_and_cancel(
    tmp_path: Path,
):
    store = SessionStore(tmp_path / "data")
    events: list[str] = []
    rebuilds = [0]

    async def build_live() -> _TrackedBundle:
        rebuilds[0] += 1
        return _TrackedBundle(events, str(rebuilds[0]))

    current: list[Any] = [await build_live()]
    ready_state = [True]
    mode = ["load_error"]
    avail_gb = [16.0]
    started_cancel_job = asyncio.Event()

    async def vlm_factory() -> FakeDiagramAnalyzer:
        if mode[0] == "load_error":
            raise RuntimeError("snapshot missing")
        if mode[0] == "analyse_error":
            return FakeDiagramAnalyzer(fail_with=RuntimeError("boom"), events=events)
        if mode[0] == "timeout":
            return FakeDiagramAnalyzer(delay_s=0.3, events=events)
        if mode[0] == "cancel":
            started_cancel_job.set()
            return FakeDiagramAnalyzer(delay_s=5.0, events=events)
        return FakeDiagramAnalyzer(events=events)

    coord = AnalysisCoordinator(
        store=store,
        chat_coordinator=ChatCoordinator(),
        has_live_session=lambda: False,
        get_models=lambda: current[0],
        set_models=lambda m: current.__setitem__(0, m),
        set_ready=lambda v, _r: ready_state.__setitem__(0, v),
        rebuild_models=build_live,
        analyzer_factory=vlm_factory,
        get_available_memory_gb_fn=lambda: avail_gb[0],
        timeout_s=0.05,
    )

    try:
        sid1 = _seed_ended_session(store, png=_make_png())
        await coord.on_session_ended(sid1)
        await coord.wait_idle(timeout_s=5.0)
        assert store.get_session(sid1)["diagram_analysis"] == {  # type: ignore[index]
            "status": "failed",
            "error": "load_failed",
        }
        assert ready_state[0] is True
        assert current[0] is not None and not current[0].closed

        mode[0] = "analyse_error"
        sid2 = _seed_ended_session(store, png=_make_png())
        await coord.on_session_ended(sid2)
        await coord.wait_idle(timeout_s=5.0)
        assert store.get_session(sid2)["diagram_analysis"] == {  # type: ignore[index]
            "status": "failed",
            "error": "analysis_failed",
        }
        assert ready_state[0] is True

        mode[0] = "ok"
        avail_gb[0] = 2.0
        sid3 = _seed_ended_session(store, png=_make_png())
        await coord.on_session_ended(sid3)
        await coord.wait_idle(timeout_s=5.0)
        assert store.get_session(sid3)["diagram_analysis"] == {  # type: ignore[index]
            "status": "failed",
            "error": "not_enough_memory",
        }
        assert ready_state[0] is True

        avail_gb[0] = 16.0
        mode[0] = "timeout"
        sid4 = _seed_ended_session(store, png=_make_png())
        await coord.on_session_ended(sid4)
        await coord.wait_idle(timeout_s=5.0)
        assert store.get_session(sid4)["diagram_analysis"] == {  # type: ignore[index]
            "status": "failed",
            "error": "timeout",
        }
        assert ready_state[0] is True

        mode[0] = "cancel"
        sid5 = _seed_ended_session(store, png=_make_png())
        await coord.on_session_ended(sid5)
        await asyncio.wait_for(started_cancel_job.wait(), timeout=2.0)
        await asyncio.sleep(0.02)
        coord.cancel_current_job()
        await coord.wait_idle(timeout_s=5.0)
        assert store.get_session(sid5)["diagram_analysis"] == {  # type: ignore[index]
            "status": "failed",
            "error": "cancelled",
        }
        assert ready_state[0] is True
        assert rebuilds[0] == 6
    finally:
        await coord.shutdown()
        if current[0] is not None:
            current[0].close()


async def test_coordinator_waits_for_live_session_delete_and_shutdown(tmp_path: Path):
    store = SessionStore(tmp_path / "data")
    events: list[str] = []
    live_active = [True]
    rebuilds = [0]

    async def build_live() -> _TrackedBundle:
        rebuilds[0] += 1
        return _TrackedBundle(events, str(rebuilds[0]))

    current: list[Any] = [await build_live()]
    ready_state = [True]
    running_gate = asyncio.Event()
    release_gate = asyncio.Event()

    class _GatedAnalyzer(FakeDiagramAnalyzer):
        async def analyse(
            self,
            image_png: bytes,
            context: str,
            *,
            max_tokens: int = 700,
        ) -> str:
            running_gate.set()
            await release_gate.wait()
            return await super().analyse(image_png, context, max_tokens=max_tokens)

    analyzers: list[_GatedAnalyzer] = []

    async def vlm_factory() -> _GatedAnalyzer:
        a = _GatedAnalyzer(events=events)
        analyzers.append(a)
        return a

    coord = AnalysisCoordinator(
        store=store,
        chat_coordinator=ChatCoordinator(),
        has_live_session=lambda: live_active[0],
        get_models=lambda: current[0],
        set_models=lambda m: current.__setitem__(0, m),
        set_ready=lambda v, _r: ready_state.__setitem__(0, v),
        rebuild_models=build_live,
        analyzer_factory=vlm_factory,
        get_available_memory_gb_fn=lambda: 16.0,
        idle_poll_s=0.02,
    )

    try:
        sid_pending_del = _seed_ended_session(store, png=_make_png())
        sid_run_del = _seed_ended_session(store, png=_make_png())
        await coord.on_session_ended(sid_pending_del)
        await coord.on_session_ended(sid_run_del)
        await asyncio.sleep(0.06)
        assert not running_gate.is_set()
        assert store.get_session(sid_pending_del)["diagram_analysis"] == {"status": "pending"}  # type: ignore[index]

        store.delete_session(sid_pending_del)
        coord.on_session_deleted(sid_pending_del)

        live_active[0] = False
        coord.notify_idle()
        await asyncio.wait_for(running_gate.wait(), timeout=2.0)

        store.delete_session(sid_run_del)
        coord.on_session_deleted(sid_run_del)
        release_gate.set()
        await coord.wait_idle(timeout_s=5.0)

        assert len(analyzers) == 1
        assert not store.session_exists(sid_pending_del)
        assert not store.session_exists(sid_run_del)
        assert ready_state[0] is True

        running_gate.clear()
        release_gate.clear()
        sid_shutdown = _seed_ended_session(store, png=_make_png())
        rebuilds_before = rebuilds[0]
        await coord.on_session_ended(sid_shutdown)
        await asyncio.wait_for(running_gate.wait(), timeout=2.0)
        await coord.shutdown()
        assert analyzers[-1].closed is True
        assert rebuilds[0] == rebuilds_before
    finally:
        if current[0] is not None:
            current[0].close()


def test_recover_stale_marks_pending_and_running_as_interrupted(tmp_path: Path):
    store = SessionStore(tmp_path / "data")
    sid_pending = _seed_ended_session(store, png=_make_png(), analysis={"status": "pending"})
    sid_running = _seed_ended_session(store, png=_make_png(), analysis={"status": "running"})
    sid_done = _seed_ended_session(
        store,
        png=_make_png(),
        analysis={"status": "done", "text": "Already analysed"},
    )
    recovered = store.recover_stale()
    assert recovered == 2
    assert store.get_session(sid_pending)["diagram_analysis"] == {  # type: ignore[index]
        "status": "failed",
        "error": "interrupted",
    }
    assert store.get_session(sid_running)["diagram_analysis"] == {  # type: ignore[index]
        "status": "failed",
        "error": "interrupted",
    }
    assert store.get_session(sid_done)["diagram_analysis"]["status"] == "done"  # type: ignore[index]


def test_http_ws_refusals_during_analysis_and_retry_endpoint(tmp_path: Path):
    data_dir = tmp_path / "data"
    events: list[str] = []
    entered_vlm = threading.Event()
    release_vlm = threading.Event()
    build_count = [0]

    async def models_factory() -> _TrackedBundle:
        build_count[0] += 1
        return _TrackedBundle(events, str(build_count[0]))

    class _BlockingAnalyzer(FakeDiagramAnalyzer):
        async def analyse(
            self,
            image_png: bytes,
            context: str,
            *,
            max_tokens: int = 700,
        ) -> str:
            entered_vlm.set()
            await asyncio.to_thread(release_vlm.wait, 5.0)
            return await super().analyse(image_png, context, max_tokens=max_tokens)

    async def vlm_factory() -> _BlockingAnalyzer:
        return _BlockingAnalyzer(events=events)

    app = create_server_app(
        models_factory=models_factory,
        analyzer_factory=vlm_factory,
        available_memory_gb_fn=lambda: 16.0,
        data_dir=data_dir,
        session_token=TOKEN,
        web_dist_dir=None,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers=_headers()) as ws:
            ws.send_json(
                {
                    "type": "session.hello",
                    "mode": "new",
                    "session_mode": "system_design",
                    "topic": "Design a URL shortener",
                }
            )
            welcome = ws.receive_json()
            assert welcome["type"] == "session.welcome"
            sid = welcome["session_id"]

            put_resp = client.put(
                f"/api/sessions/{sid}/workspace",
                json={
                    "notes": "Cache layer with Redis",
                    "diagram": None,
                    "diagram_png": base64.b64encode(_make_png(1600, 800)).decode("ascii"),
                },
                headers=_headers(),
            )
            assert put_resp.status_code == 204

            retry_live = client.post(
                f"/api/sessions/{sid}/diagram-analysis/retry",
                headers=_headers(),
            )
            assert retry_live.status_code == 409

            ws.send_json({"type": "session.end", "ctrl_seq": 1})
            saw_ended = False
            for _ in range(200):
                raw = ws.receive()
                if raw.get("type") == "websocket.close":
                    break
                text = raw.get("text")
                if not isinstance(text, str):
                    continue
                msg = json.loads(text)
                if msg.get("type") == "session.state" and msg.get("state") == "ended":
                    saw_ended = True
                    break
            assert saw_ended

        _wait_until(lambda: entered_vlm.is_set(), timeout_s=3.0)

        health_during = client.get("/health", headers=_headers())
        assert health_during.status_code == 503
        assert health_during.json()["ready"] is False
        assert health_during.json()["reason"] == "analyzing_diagram"

        chat_during = client.post(
            f"/api/sessions/{sid}/chat",
            json={"message": "Review my design"},
            headers=_headers(),
        )
        assert chat_during.status_code == 503
        assert chat_during.json()["code"] == "models_warming_up"

        topic_during = client.post(
            "/api/topics/generate",
            json={"mode": "system_design"},
            headers=_headers(),
        )
        assert topic_during.status_code == 503
        assert topic_during.json()["code"] == "models_warming_up"

        retry_running = client.post(
            f"/api/sessions/{sid}/diagram-analysis/retry",
            headers=_headers(),
        )
        assert retry_running.status_code == 409

        with client.websocket_connect("/ws", headers=_headers()) as ws_refused:
            raw = ws_refused.receive()
            assert raw["type"] == "websocket.close"
            assert raw["code"] == 4003

        release_vlm.set()

        _wait_until(
            lambda: client.get("/health", headers=_headers()).status_code == 200,
            timeout_s=5.0,
        )
        detail = client.get(f"/api/sessions/{sid}", headers=_headers()).json()
        assert detail["diagram_analysis"]["status"] == "done"
        assert "Cache layer with Redis" in detail["diagram_analysis"]["text"]

        no_cookie = client.post(
            f"/api/sessions/{sid}/diagram-analysis/retry",
            headers=_headers(with_cookie=False),
        )
        assert no_cookie.status_code == 403
        bad_origin = client.post(
            f"/api/sessions/{sid}/diagram-analysis/retry",
            headers=_headers(origin="http://evil.example"),
        )
        assert bad_origin.status_code == 403

        missing_sid = generate_session_id()
        not_found = client.post(
            f"/api/sessions/{missing_sid}/diagram-analysis/retry",
            headers=_headers(),
        )
        assert not_found.status_code == 404

        store = SessionStore(data_dir)
        no_png_sid = _seed_ended_session(store, png=None)
        no_png_retry = client.post(
            f"/api/sessions/{no_png_sid}/diagram-analysis/retry",
            headers=_headers(),
        )
        assert no_png_retry.status_code == 404

        store.update_diagram_analysis(sid, {"status": "failed", "error": "timeout"})
        entered_vlm.clear()
        retry_ok = client.post(
            f"/api/sessions/{sid}/diagram-analysis/retry",
            headers=_headers(),
        )
        assert retry_ok.status_code == 200
        assert retry_ok.json() == {"status": "pending"}
        _wait_until(
            lambda: (
                client.get(f"/api/sessions/{sid}", headers=_headers()).json()["diagram_analysis"][
                    "status"
                ]
                == "done"
            ),
            timeout_s=5.0,
        )

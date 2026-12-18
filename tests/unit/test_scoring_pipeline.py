import asyncio
import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from starlette.testclient import TestClient

from voice_agent.analysis.coordinator import AnalysisCoordinator
from voice_agent.config import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.app import create_app
from voice_agent.http.chat_api import ChatCoordinator
from voice_agent.models.fake_vlm import FakeDiagramAnalyzer
from voice_agent.models.fakes import FakeLLM
from voice_agent.scoring.fake_reply import scripted_fake_scoring_reply
from voice_agent.storage.sessions import SessionStore, generate_session_id, utc_iso

BASE_URL = "http://127.0.0.1:8765"
AUTH_HEADERS = {"origin": BASE_URL, "cookie": "va_session=tok"}


def _make_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), (240, 240, 240)).save(buf, format="PNG")
    return buf.getvalue()


class _RecordingBundle:
    def __init__(self, events: list[str], label: str, llm: FakeLLM) -> None:
        self.events = events
        self.label = label
        self.llm = llm
        self.closed = False

    def close(self) -> None:
        self.closed = True
        self.events.append(f"live.close:{self.label}")


def _seed_session(
    store: SessionStore,
    *,
    mode: str = "system_design",
    user_text: str = "",
    notes: str = "",
    png: bytes | None = None,
    metrics: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> str:
    sid = generate_session_id()
    now = utc_iso()
    transcript = []
    if user_text:
        transcript.append(
            {
                "speaker": "user",
                "text": user_text,
                "status": "final",
                "turn_id": 1,
                "played_ms": None,
                "at_ms": 1000,
            }
        )
    rec: dict[str, Any] = {
        "schema_version": 1,
        "id": sid,
        "mode": mode,
        "title": "Design a rate limiter" if mode == "system_design" else "Night buses",
        "topic": "Design a rate limiter" if mode == "system_design" else "Night buses",
        "started_at": now,
        "ended_at": now,
        "active_duration_ms": 90_000,
        "status": "ended",
        "turns": len(transcript),
        "transcript": transcript,
        "diagram_analysis": {"status": "pending" if png is not None else "none"},
        "scorecard": {"status": "pending" if mode == "system_design" else "none"},
        "written_evaluation": {"status": "pending" if mode == "toastmasters" else "none"},
    }
    if metrics is not None:
        rec["metrics"] = metrics
    if extra:
        rec.update(extra)
    store.save_session(rec)
    if notes or png is not None:
        store.save_workspace(sid, notes=notes, diagram=None, diagram_png=png)
    return sid


def _make_scoring_llm(worker: GpuWorker, events: list[str]) -> FakeLLM:
    def _answer(messages: Any) -> str:
        events.append("llm.chat_stream")
        return scripted_fake_scoring_reply(messages) or "{}"

    return FakeLLM(worker, chat_answer=_answer)


@pytest.mark.unit
async def test_pipeline_order_diagram_then_rebuild_then_scorecard_with_readiness(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "data")
    events: list[str] = []
    with GpuWorker() as worker:
        llm = _make_scoring_llm(worker, events)
        builds = [0]

        async def build_live() -> _RecordingBundle:
            builds[0] += 1
            events.append(f"live.build:{builds[0]}")
            return _RecordingBundle(events, str(builds[0]), llm)

        current: list[Any] = [await build_live()]
        ready_history: list[tuple[bool, str]] = []

        def set_ready(val: bool, reason: str) -> None:
            ready_history.append((val, reason))
            events.append(f"ready:{val}:{reason}")

        async def make_vlm() -> FakeDiagramAnalyzer:
            events.append("vlm.load")
            return FakeDiagramAnalyzer(events=events)

        coord = AnalysisCoordinator(
            store=store,
            chat_coordinator=ChatCoordinator(),
            has_live_session=lambda: False,
            get_models=lambda: current[0],
            set_models=lambda m: current.__setitem__(0, m),
            set_ready=set_ready,
            rebuild_models=build_live,
            analyzer_factory=make_vlm,
            get_available_memory_gb_fn=lambda: 16.0,
            modes=load_modes(),
        )

        long_speech = " ".join(
            [
                "I would start with stateless API servers and a Redis cache in front of PostgreSQL "
                "and shard by tenant id to handle peak traffic with low tail latency."
            ]
            * 3
        )
        sid = _seed_session(
            store,
            mode="system_design",
            user_text=long_speech,
            notes="API: POST /v1/limit\nScale: 100k QPS",
            png=_make_png(),
        )
        assert await coord.on_session_ended(sid) is True
        await coord.wait_idle(timeout_s=5.0)

        rec = store.get_session(sid)
        assert rec is not None
        assert rec["diagram_analysis"]["status"] == "done"
        assert rec["scorecard"]["status"] == "done"
        assert len(rec["scorecard"]["axes"]) == 6
        assert len(rec["scorecard"]["drills"]) == 3
        assert rec["scorecard"]["overall_score"] is not None

        assert events.index("vlm.load") < events.index("live.build:2")
        assert events.index("live.build:2") < events.index("llm.chat_stream")
        assert ready_history[-1] == (True, "ready")
        assert any(r == (False, "scoring") for r in ready_history)

        prompt_text = llm.chat_calls[-1]["messages"][1]["content"]
        assert "API: POST /v1/limit" in prompt_text
        assert rec["diagram_analysis"]["text"] in prompt_text
        assert "stateless API servers" in prompt_text
        await coord.shutdown()


@pytest.mark.unit
async def test_pipeline_skip_delete_recovery_and_failure_restores_readiness(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "data")
    events: list[str] = []
    ready_state = [True]
    with GpuWorker() as worker:
        failing_llm = FakeLLM(worker, fail_with=RuntimeError("boom"))
        bundle = _RecordingBundle(events, "1", failing_llm)

        def set_ready(val: bool, reason: str) -> None:
            ready_state[0] = val
            events.append(f"ready:{val}:{reason}")

        coord = AnalysisCoordinator(
            store=store,
            chat_coordinator=ChatCoordinator(),
            has_live_session=lambda: False,
            get_models=lambda: bundle,
            set_models=lambda _: None,
            set_ready=set_ready,
            rebuild_models=lambda: asyncio.sleep(0, result=bundle),
            analyzer_factory=lambda: asyncio.sleep(0, result=FakeDiagramAnalyzer()),
            modes=load_modes(),
        )

        sid_short = _seed_session(store, mode="system_design", user_text="Too short answer.")
        await coord.on_session_ended(sid_short)
        await coord.wait_idle(timeout_s=5.0)
        rec_short = store.get_session(sid_short)
        assert rec_short is not None
        assert rec_short["scorecard"]["status"] == "skipped"
        assert ready_state[0] is True

        sid_tm_empty = _seed_session(store, mode="toastmasters", user_text="")
        await coord.on_session_ended(sid_tm_empty)
        await coord.wait_idle(timeout_s=5.0)
        rec_tm = store.get_session(sid_tm_empty)
        assert rec_tm is not None
        assert rec_tm["written_evaluation"]["status"] == "skipped"

        long_speech = " ".join(["word"] * 50)
        sid_fail = _seed_session(store, mode="system_design", user_text=long_speech)
        await coord.on_session_ended(sid_fail)
        await coord.wait_idle(timeout_s=5.0)
        rec_fail = store.get_session(sid_fail)
        assert rec_fail is not None
        assert rec_fail["scorecard"]["status"] == "failed"
        assert ready_state[0] is True

        sid_del = _seed_session(store, mode="system_design", user_text=long_speech)
        store.delete_session(sid_del)
        coord.on_session_deleted(sid_del)
        assert await coord.on_session_ended(sid_del) is False

        sid_stale = _seed_session(
            store,
            mode="toastmasters",
            user_text="hello world",
            extra={"written_evaluation": {"status": "running"}, "scorecard": {"status": "pending"}},
        )
        assert store.recover_stale() == 1
        rec_stale = store.get_session(sid_stale)
        assert rec_stale is not None
        assert rec_stale["written_evaluation"] == {"status": "failed", "error": "interrupted"}
        assert rec_stale["scorecard"] == {"status": "failed", "error": "interrupted"}
        await coord.shutdown()


@pytest.mark.unit
def test_retry_endpoints_auth_status_codes_and_toastmasters_written_eval(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "data")
    live_id: list[str | None] = [None]
    enqueued: list[tuple[str, str]] = []

    class _FakeCoord:
        def is_session_active(self, sid: str, *, kind: str | None = None) -> bool:
            return (sid, kind) in enqueued

        async def enqueue_retry(self, sid: str, *, kind: str = "diagram") -> bool:
            enqueued.append((sid, kind))
            store.update_session_fields(sid, {kind: {"status": "pending"}})
            return True

        def on_session_deleted(self, sid: str) -> None:
            del sid

    sd_id = _seed_session(
        store,
        mode="system_design",
        user_text=" ".join(["api"] * 45),
        extra={"scorecard": {"status": "failed", "error": "timeout"}},
    )
    tm_id = _seed_session(
        store,
        mode="toastmasters",
        user_text="Good evening everyone.",
        extra={"written_evaluation": {"status": "failed", "error": "timeout"}},
    )

    class _FakeWs:
        @property
        def active_session_id(self) -> str | None:
            return live_id[0]

    app = create_app(
        session_token="tok",
        session_store=store,
        ws_manager=_FakeWs(),
        ready=True,
        analysis_coordinator=_FakeCoord(),
    )
    with TestClient(app, base_url=BASE_URL) as client:
        assert client.post(f"/api/sessions/{sd_id}/scorecard/retry").status_code == 403
        assert (
            client.post(f"/api/sessions/{tm_id}/scorecard/retry", headers=AUTH_HEADERS).status_code
            == 404
        )
        assert (
            client.post(
                f"/api/sessions/{sd_id}/written-evaluation/retry", headers=AUTH_HEADERS
            ).status_code
            == 404
        )

        live_id[0] = sd_id
        assert (
            client.post(f"/api/sessions/{sd_id}/scorecard/retry", headers=AUTH_HEADERS).status_code
            == 409
        )
        live_id[0] = None

        r1 = client.post(f"/api/sessions/{sd_id}/scorecard/retry", headers=AUTH_HEADERS)
        assert r1.status_code == 200
        assert r1.json() == {"status": "pending"}
        assert (
            client.post(f"/api/sessions/{sd_id}/scorecard/retry", headers=AUTH_HEADERS).status_code
            == 409
        )

        r2 = client.post(f"/api/sessions/{tm_id}/written-evaluation/retry", headers=AUTH_HEADERS)
        assert r2.status_code == 200
        assert r2.json() == {"status": "pending"}
        assert (
            client.post(
                f"/api/sessions/{tm_id}/written-evaluation/retry", headers=AUTH_HEADERS
            ).status_code
            == 409
        )


@pytest.mark.asyncio
async def test_scoring_sets_not_ready_before_disk_write_while_holding_chat_slot(
    tmp_path: Path,
) -> None:
    import threading

    store = SessionStore(tmp_path / "data")
    sid = _seed_session(
        store,
        mode="system_design",
        user_text=" ".join(["rate", "limiter"] * 25),
    )
    running_entered = threading.Event()
    allow_running_write = threading.Event()
    orig_update = store.update_session_fields

    def _blocking_update(session_id: str, fields: dict[str, Any]) -> bool:
        if fields.get("scorecard") == {"status": "running"}:
            running_entered.set()
            allow_running_write.wait(timeout=5.0)
        return orig_update(session_id, fields)

    store.update_session_fields = _blocking_update  # type: ignore[method-assign]

    events: list[str] = []
    ready_state: list[tuple[bool, str]] = [(True, "ready")]
    chat = ChatCoordinator()
    with GpuWorker() as worker:
        llm = _make_scoring_llm(worker, events)
        bundle = _RecordingBundle(events, "initial", llm)
        coord = AnalysisCoordinator(
            store=store,
            chat_coordinator=chat,
            has_live_session=lambda: False,
            get_models=lambda: bundle,
            set_models=lambda _b: None,
            set_ready=lambda ok, reason="ready": ready_state.__setitem__(0, (ok, reason)),
            rebuild_models=lambda: asyncio.sleep(0, result=bundle),
            analyzer_factory=lambda: asyncio.sleep(0, result=FakeDiagramAnalyzer()),
            modes=load_modes(),
        )
        assert await coord.on_session_ended(sid) is True
        await asyncio.to_thread(running_entered.wait, 5.0)
        assert running_entered.is_set()
        assert chat.is_busy is True
        assert ready_state[0] == (False, "scoring")
        allow_running_write.set()
        await coord.wait_idle(timeout_s=5.0)
        assert chat.is_busy is False
        assert ready_state[0] == (True, "ready")
        await coord.shutdown()

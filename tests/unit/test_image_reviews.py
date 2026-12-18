import io
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from voice_agent.analysis.coordinator import AnalysisCoordinator
from voice_agent.config.analysis import MAX_IMAGE_REVIEWS_PER_SESSION
from voice_agent.http.app import create_app
from voice_agent.http.chat_api import ChatCoordinator
from voice_agent.http.middleware import DEFAULT_PORT, SESSION_COOKIE_NAME
from voice_agent.models.fake_vlm import FakeDiagramAnalyzer
from voice_agent.storage.images import (
    ImageValidationError,
    create_image_review,
    get_image_review,
    get_image_review_bytes,
    list_image_reviews,
    validate_and_downscale_image,
)
from voice_agent.storage.sessions import PayloadTooLargeError, SessionStore

ORIGIN = f"http://127.0.0.1:{DEFAULT_PORT}"
HOST = f"127.0.0.1:{DEFAULT_PORT}"


def _encode_image(fmt: str, size: tuple[int, int] = (80, 60)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, (40, 140, 200)).save(buf, format=fmt)
    return buf.getvalue()


def _animated_webp() -> bytes:
    buf = io.BytesIO()
    f1 = Image.new("RGB", (16, 16), (255, 0, 0))
    f2 = Image.new("RGB", (16, 16), (0, 255, 0))
    f1.save(buf, format="WEBP", save_all=True, append_images=[f2], duration=100)
    return buf.getvalue()


def _seed_session(store: SessionStore, sid: str, *, with_diagram: bool = True) -> None:
    store.save_session(
        {
            "schema_version": 1,
            "id": sid,
            "mode": "system_design",
            "title": "Chat system",
            "topic": "Design a chat system",
            "started_at": "2026-04-12T10:00:00Z",
            "ended_at": "2026-04-12T10:15:00Z",
            "active_duration_ms": 900000,
            "status": "ended",
            "turns": 1,
            "transcript": [
                {
                    "speaker": "user",
                    "text": "WebSockets fan out messages through Kafka.",
                    "status": "final",
                    "turn_id": 1,
                    "played_ms": None,
                    "at_ms": 1000,
                }
            ],
            "diagram_analysis": {"status": "none"},
            "scorecard": {"status": "none"},
            "written_evaluation": {"status": "none"},
            "audio": {
                "recorded": False,
                "duration_ms": 0,
                "compression": {"status": "none"},
                "bytes": 0,
            },
        }
    )
    if with_diagram:
        store.save_workspace(
            sid,
            notes="Kafka partitions by channel.",
            diagram=None,
            diagram_png=_encode_image("PNG"),
        )


class _DummyLiveBundle:
    def __init__(self, events: list[str]) -> None:
        self._events = events
        self.closed = False

    def close(self) -> None:
        self.closed = True
        self._events.append("live.close")


def test_image_validation_magic_bytes_dimensions_animated_size_and_downscale() -> None:
    png_out, ext_png = validate_and_downscale_image(_encode_image("PNG", (2400, 1200)))
    assert ext_png == "png"
    decoded = Image.open(io.BytesIO(png_out))
    assert max(decoded.size) == 1024

    jpg_out, ext_jpg = validate_and_downscale_image(_encode_image("JPEG", (200, 100)))
    assert ext_jpg == "jpg"
    assert Image.open(io.BytesIO(jpg_out)).size == (200, 100)

    webp_out, ext_webp = validate_and_downscale_image(_encode_image("WEBP", (120, 80)))
    assert ext_webp == "png"
    assert Image.open(io.BytesIO(webp_out)).size == (120, 80)

    with pytest.raises(ImageValidationError) as exc_magic:
        validate_and_downscale_image(b"GIF89a" + b"\x00" * 32)
    assert exc_magic.value.code == "unsupported_format"

    with pytest.raises(ImageValidationError) as exc_corrupt:
        validate_and_downscale_image(b"\x89PNG\r\n\x1a\n" + b"not valid png payload")
    assert exc_corrupt.value.code == "invalid_image"

    with pytest.raises(ImageValidationError) as exc_anim:
        validate_and_downscale_image(_animated_webp())
    assert exc_anim.value.code == "animated_image"

    huge = _encode_image("PNG", (8001, 10))
    with pytest.raises(ImageValidationError) as exc_huge:
        validate_and_downscale_image(huge)
    assert exc_huge.value.code == "image_too_large"

    with pytest.raises(PayloadTooLargeError):
        validate_and_downscale_image(b"\x89PNG\r\n\x1a\n" + b"\x00" * (10 * 1024 * 1024))


async def test_image_review_coordinator_ordering_ready_restored_and_delete(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    sid = "20260412T100000Z-img001"
    _seed_session(store, sid)
    events: list[str] = []
    ready_states: list[tuple[bool, str]] = []
    holder: dict[str, Any] = {"models": _DummyLiveBundle(events)}
    analyzers: list[FakeDiagramAnalyzer] = []

    async def rebuild() -> _DummyLiveBundle:
        events.append("live.build")
        return _DummyLiveBundle(events)

    async def factory() -> FakeDiagramAnalyzer:
        a = FakeDiagramAnalyzer(events=events)
        analyzers.append(a)
        return a

    coord = AnalysisCoordinator(
        store=store,
        chat_coordinator=ChatCoordinator(),
        has_live_session=lambda: False,
        get_models=lambda: holder["models"],
        set_models=lambda m: holder.__setitem__("models", m),
        set_ready=lambda r, reason: ready_states.append((r, reason)),
        rebuild_models=rebuild,
        analyzer_factory=factory,
        get_available_memory_gb_fn=lambda: 12.0,
        idle_poll_s=0.01,
    )
    review = create_image_review(
        store,
        sid,
        image_bytes=_encode_image("PNG", (1600, 800)),
        filename="arch.png",
        question="Is the Kafka partitioning bottlenecked?",
    )
    assert await coord.enqueue_image_review(sid, review["id"]) is True
    await coord.wait_idle(timeout_s=5.0)
    await coord.shutdown()

    assert events == [
        "live.close",
        "analyzer.load",
        "analyzer.analyse",
        "analyzer.close",
        "live.build",
    ]
    assert ready_states[0] == (False, "analyzing")
    assert ready_states[-1] == (True, "ready")
    assert holder["models"] is not None
    assert "Is the Kafka partitioning bottlenecked?" in analyzers[0].calls[0]["context"]

    done = get_image_review(store, sid, review["id"])
    assert done is not None
    assert done["status"] == "done"
    assert done["text"] is not None
    assert "Is the Kafka partitioning bottlenecked?" in done["text"]


async def test_image_review_memory_guard_and_recovery(tmp_path: Path) -> None:
    store = SessionStore(tmp_path)
    sid = "20260412T101000Z-img002"
    _seed_session(store, sid)
    events: list[str] = []
    ready_states: list[tuple[bool, str]] = []
    holder: dict[str, Any] = {"models": _DummyLiveBundle(events)}

    async def rebuild() -> _DummyLiveBundle:
        events.append("live.build")
        return _DummyLiveBundle(events)

    async def factory() -> FakeDiagramAnalyzer:
        return FakeDiagramAnalyzer(events=events)

    coord = AnalysisCoordinator(
        store=store,
        chat_coordinator=ChatCoordinator(),
        has_live_session=lambda: False,
        get_models=lambda: holder["models"],
        set_models=lambda m: holder.__setitem__("models", m),
        set_ready=lambda r, reason: ready_states.append((r, reason)),
        rebuild_models=rebuild,
        analyzer_factory=factory,
        get_available_memory_gb_fn=lambda: 2.0,
        idle_poll_s=0.01,
    )
    review = create_image_review(
        store, sid, image_bytes=_encode_image("PNG"), filename="lowmem.png"
    )
    await coord.enqueue_image_review(sid, review["id"])
    await coord.wait_idle(timeout_s=5.0)
    await coord.shutdown()

    failed = get_image_review(store, sid, review["id"])
    assert failed is not None
    assert failed["status"] == "failed"
    assert failed["error"] == "not_enough_memory"
    assert ready_states[-1] == (True, "ready")

    stuck = create_image_review(store, sid, image_bytes=_encode_image("PNG"), filename="stuck.png")
    assert stuck["status"] == "pending"
    assert store.recover_stale() == 1
    recovered = get_image_review(store, sid, stuck["id"])
    assert recovered is not None
    assert recovered["status"] == "failed"
    assert recovered["error"] == "interrupted"


def test_image_reviews_http_endpoints_max_10_live_busy_delete_retry_and_auth(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    sid = "20260412T102000Z-img003"
    _seed_session(store, sid, with_diagram=True)
    live_state: dict[str, str | None] = {"id": None}
    busy_state: dict[str, bool] = {"busy": False}

    class _StubCoord:
        def is_busy(self) -> bool:
            return busy_state["busy"]

        def is_session_active(self, *_args: Any, **_kwargs: Any) -> bool:
            return False

        async def enqueue_image_review(self, _sid: str, _img_id: str) -> bool:
            return True

        def on_image_review_deleted(self, _sid: str, _img_id: str) -> None:
            return None

    app = create_app(
        port=DEFAULT_PORT,
        session_token="tok-img",
        session_store=store,
        analysis_coordinator=_StubCoord(),
        web_dist_dir=None,
    )

    class _WsStub:
        @property
        def active_session_id(self) -> str | None:
            return live_state["id"]

    app2 = create_app(
        port=DEFAULT_PORT,
        session_token="tok-img",
        session_store=store,
        ws_manager=_WsStub(),
        analysis_coordinator=_StubCoord(),
        web_dist_dir=None,
    )
    del app
    client = TestClient(app2, base_url=ORIGIN)
    headers = {
        "host": HOST,
        "origin": ORIGIN,
        "cookie": f"{SESSION_COOKIE_NAME}=tok-img",
    }

    unauth = client.get(f"/api/sessions/{sid}/image-reviews", headers={"host": HOST})
    assert unauth.status_code == 403

    no_origin = client.post(
        f"/api/sessions/{sid}/image-reviews",
        data={"use_session_diagram": "true"},
        headers={"host": HOST, "cookie": f"{SESSION_COOKIE_NAME}=tok-img"},
    )
    assert no_origin.status_code == 403

    live_state["id"] = sid
    refused_live = client.post(
        f"/api/sessions/{sid}/image-reviews",
        data={"use_session_diagram": "true"},
        headers=headers,
    )
    assert refused_live.status_code == 409
    assert refused_live.json()["code"] == "live_session"
    live_state["id"] = None

    busy_state["busy"] = True
    refused_busy = client.post(
        f"/api/sessions/{sid}/image-reviews",
        data={"use_session_diagram": "true"},
        headers=headers,
    )
    assert refused_busy.status_code == 409
    assert refused_busy.json()["code"] == "analysis_busy"
    busy_state["busy"] = False

    created_ids: list[str] = []
    for idx in range(MAX_IMAGE_REVIEWS_PER_SESSION):
        if idx == 0:
            resp = client.post(
                f"/api/sessions/{sid}/image-reviews",
                data={"use_session_diagram": "true", "question": "Check diagram"},
                headers=headers,
            )
        else:
            resp = client.post(
                f"/api/sessions/{sid}/image-reviews",
                files={"file": (f"img{idx}.png", _encode_image("PNG"), "image/png")},
                data={"question": f"Question {idx}"},
                headers=headers,
            )
        assert resp.status_code == 201
        created_ids.append(resp.json()["id"])

    eleventh = client.post(
        f"/api/sessions/{sid}/image-reviews",
        files={"file": ("extra.png", _encode_image("PNG"), "image/png")},
        headers=headers,
    )
    assert eleventh.status_code == 409
    assert eleventh.json()["code"] == "max_reviews_reached"

    listed = client.get(f"/api/sessions/{sid}/image-reviews", headers=headers)
    assert listed.status_code == 200
    assert len(listed.json()) == MAX_IMAGE_REVIEWS_PER_SESSION

    first_id = created_ids[0]
    img_resp = client.get(f"/api/sessions/{sid}/image-reviews/{first_id}/image", headers=headers)
    assert img_resp.status_code == 200
    assert img_resp.headers["content-type"] == "image/png"
    assert get_image_review_bytes(store, sid, first_id) is not None

    del_resp = client.delete(f"/api/sessions/{sid}/image-reviews/{first_id}", headers=headers)
    assert del_resp.status_code == 204
    assert get_image_review(store, sid, first_id) is None
    assert len(list_image_reviews(store, sid)) == MAX_IMAGE_REVIEWS_PER_SESSION - 1

    store.recover_stale()
    second_id = created_ids[1]
    retry_resp = client.post(
        f"/api/sessions/{sid}/image-reviews/{second_id}/retry", headers=headers
    )
    assert retry_resp.status_code == 200
    assert retry_resp.json()["status"] == "pending"

    assert store.delete_session(sid) is True
    assert not (tmp_path / "sessions" / sid).exists()

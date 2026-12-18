import asyncio
import json
import random
from pathlib import Path
from typing import Any

import pytest
from starlette.testclient import TestClient

from voice_agent.config.modes import DEFAULT_MODES_PATH, load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.app import create_app
from voice_agent.http.middleware import SESSION_COOKIE_NAME
from voice_agent.http.ws import CLOSE_TOPIC_REPEAT, WebSocketSessionManager
from voice_agent.models.fakes import FakeFinalSTT, FakeLLM, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.models.protocols import LLM, TTS, VAD, FinalSTT, StreamingSTT
from voice_agent.storage.sessions import SessionStore, generate_session_id, utc_iso
from voice_agent.topics import (
    CURATED_POOLS,
    GENERATION_FAILED_MESSAGE,
    TopicGenerationError,
    clean_generated_topic,
    find_repeat_in_records,
    generate_topic_with_llm,
    is_topic_repeat,
    list_used_topics,
    normalize_topic,
)

pytestmark = pytest.mark.unit

FIXTURES_PATH = Path(__file__).resolve().parents[1] / "fixtures" / "topic_cases.json"
ORIGIN = "http://127.0.0.1:8765"
TOKEN = "test-topic-token"


class _FakeModels:
    def __init__(self, worker: GpuWorker, llm: FakeLLM) -> None:
        self.vad: VAD = FakeVAD()
        self.streaming_stt: StreamingSTT = FakeStreamingSTT(worker)
        self.final_stt: FinalSTT = FakeFinalSTT(worker)
        self.llm: LLM = llm
        self.tts: TTS = FakeTTS(worker)


def _save_session(
    store: SessionStore,
    *,
    mode: str,
    title: str,
    status: str = "ended",
    started_at: str | None = None,
) -> str:
    sid = generate_session_id()
    store.save_session(
        {
            "schema_version": 1,
            "id": sid,
            "mode": mode,
            "title": title,
            "topic": title,
            "started_at": started_at or utc_iso(),
            "ended_at": utc_iso() if status == "ended" else None,
            "active_duration_ms": 120000,
            "status": status,
            "turns": 2,
            "transcript": [],
            "diagram_analysis": {"status": "none"},
        }
    )
    return sid


def _headers() -> dict[str, str]:
    return {
        "Host": "127.0.0.1:8765",
        "Origin": ORIGIN,
        "Cookie": f"{SESSION_COOKIE_NAME}={TOKEN}",
    }


def test_shared_fixtures_repeat_and_mode_isolation() -> None:
    fixtures = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    for case in fixtures["normalize_cases"]:
        assert normalize_topic(case["input"]) == case["expected"]
    for case in fixtures["repeat_cases"]:
        assert is_topic_repeat(case["candidate"], case["existing"]) is case["expected"], case[
            "name"
        ]
    for case in fixtures["mode_isolation_cases"]:
        records = [
            {
                "id": f"s-{idx}",
                "mode": item["mode"],
                "title": item["title"],
                "started_at": "2026-12-10T10:00:00Z",
            }
            for idx, item in enumerate(case["used"])
            if item["mode"] == case["query_mode"]
        ]
        hit = find_repeat_in_records(case["query_topic"], records)
        assert (hit is not None) is case["expected_repeat"], case["name"]


def test_curated_pools_have_at_least_40_unique_non_overlapping_topics() -> None:
    for pool_name in ("system_design", "tm_standard", "tm_topics"):
        pool = CURATED_POOLS[pool_name]
        assert len(pool) >= 40, pool_name
        for i, first in enumerate(pool):
            for second in pool[i + 1 :]:
                assert not is_topic_repeat(first, second), f"{pool_name}: {first!r} vs {second!r}"


def test_used_topics_list_excludes_deleted_and_isolates_modes(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "data")
    sd_live = _save_session(
        store,
        mode="system_design",
        title="Design a URL shortener",
        status="in_progress",
        started_at="2026-12-10T10:00:00Z",
    )
    sd_del = _save_session(
        store,
        mode="system_design",
        title="Design a distributed lock manager",
        status="ended",
        started_at="2026-12-10T11:00:00Z",
    )
    _save_session(
        store,
        mode="toastmasters",
        title="The quiet power of saying no",
        status="abandoned",
        started_at="2026-12-10T12:00:00Z",
    )

    assert list_used_topics(store, "system_design") == [
        "Design a distributed lock manager",
        "Design a URL shortener",
    ]
    assert list_used_topics(store, "toastmasters") == ["The quiet power of saying no"]

    assert store.delete_session(sd_del) is True
    assert list_used_topics(store, "system_design") == ["Design a URL shortener"]
    assert store.session_exists(sd_live)


def test_clean_generated_topic_strips_formatting_and_caps_length() -> None:
    assert clean_generated_topic('1. "Topic: Design a distributed cache."') == (
        "Design a distributed cache"
    )
    assert clean_generated_topic(
        "Table Topics: What is your best memory?\nSecond line ignored"
    ) == ("What is your best memory")
    long_text = "Design " + ("distributed " * 20) + "system"
    cleaned = clean_generated_topic(long_text)
    assert len(cleaned) <= 120


def test_generate_with_fake_llm_retries_exhausts_suggestion_and_varies_seed() -> None:
    worker = GpuWorker()
    try:
        replies = iter(
            [
                '"Design a distributed rate limiter."',
                "1. Topic: Design a distributed rate limiter!",
                "Design distributed rate limiter",
                '2. "Design a global payment ledger!"',
            ]
        )
        llm = FakeLLM(worker, chat_answer=lambda _msgs: next(replies))
        topic = asyncio.run(
            generate_topic_with_llm(
                llm,
                mode="system_design",
                theme="payments",
                used_topics=[
                    "Design a distributed rate limiter",
                    *[f"Used topic {i}" for i in range(60)],
                ],
                rng=random.Random(7),
            )
        )
        assert topic == "Design a global payment ledger"
        assert len(llm.chat_calls) == 4
        for call in llm.chat_calls:
            assert call["thinking"] is False
            assert call["max_tokens"] == 40
            assert 0.65 <= call["temperature"] <= 0.90
        user_prompts = [call["messages"][1]["content"] for call in llm.chat_calls]
        assert all("Theme to focus on: payments." in p for p in user_prompts)
        assert all("Design a distributed rate limiter" in p for p in user_prompts)
        assert all("Used topic 55" not in p for p in user_prompts)
        angles = [p.splitlines()[0] for p in user_prompts]
        assert len(set(angles)) == 4

        always_repeat = FakeLLM(worker, chat_answer="Design a URL shortener")
        with pytest.raises(TopicGenerationError, match=GENERATION_FAILED_MESSAGE):
            asyncio.run(
                generate_topic_with_llm(
                    always_repeat,
                    mode="system_design",
                    used_topics=["Design a URL shortener"],
                    rng=random.Random(3),
                )
            )
        assert len(always_repeat.chat_calls) == 4

        unchanged_llm = FakeLLM(worker, chat_answer="Should not be called")
        returned = asyncio.run(
            generate_topic_with_llm(
                unchanged_llm,
                mode="system_design",
                suggestion="Design a bespoke feature store",
                used_topics=["Design a URL shortener"],
            )
        )
        assert returned == "Design a bespoke feature store"
        assert unchanged_llm.chat_calls == []
    finally:
        worker.close()


def test_topics_http_endpoints_suggestions_check_generate_refusals_and_auth(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path / "data")
    worker = GpuWorker()
    counter = {"n": 0}
    scripted = [
        "Design a streaming analytics engine",
        "Design a geo-distributed lock service",
    ]

    def next_answer(_msgs: Any) -> str:
        val = scripted[counter["n"] % len(scripted)]
        counter["n"] += 1
        return val

    llm = FakeLLM(worker, chat_answer=next_answer)
    live_holder: dict[str, str | None] = {"id": None}

    class _StubWsManager:
        @property
        def active_session_id(self) -> str | None:
            return live_holder["id"]

        async def handle_websocket(self, websocket: Any) -> None:
            del websocket

    app = create_app(
        session_token=TOKEN,
        session_store=store,
        ws_manager=_StubWsManager(),
        get_llm=lambda: llm,
        ready=True,
    )
    try:
        sid = _save_session(
            store,
            mode="system_design",
            title="Design a URL shortener",
            started_at="2026-12-10T09:00:00Z",
        )
        with TestClient(app, base_url=ORIGIN) as client:
            assert (
                client.post(
                    "/api/topics/check",
                    json={"mode": "system_design", "topic": "Design a URL shortener"},
                ).status_code
                == 403
            )
            assert (
                client.post(
                    "/api/topics/generate",
                    json={"mode": "system_design"},
                    headers={
                        "Origin": "http://evil.example",
                        "Cookie": f"{SESSION_COOKIE_NAME}={TOKEN}",
                    },
                ).status_code
                == 403
            )
            assert (
                client.get(
                    "/api/topics/suggestions?mode=system_design",
                    headers={"Origin": "http://evil.example"},
                ).status_code
                == 403
            )

            chk = client.post(
                "/api/topics/check",
                json={"mode": "system_design", "topic": "Topic: Design a URL shortener!"},
                headers=_headers(),
            )
            assert chk.status_code == 200
            assert chk.json() == {
                "ok": False,
                "session_id": sid,
                "matched_title": "Design a URL shortener",
                "started_at": "2026-12-10T09:00:00Z",
            }

            s1 = client.get(
                "/api/topics/suggestions?mode=system_design&count=6",
                headers=_headers(),
            )
            assert s1.status_code == 200
            topics_1 = s1.json()["topics"]
            assert len(topics_1) == 6
            assert all(not is_topic_repeat(t, "Design a URL shortener") for t in topics_1)

            seen_orders = {tuple(topics_1)}
            for _ in range(5):
                sn = client.get(
                    "/api/topics/suggestions?mode=system_design&count=6",
                    headers=_headers(),
                )
                seen_orders.add(tuple(sn.json()["topics"]))
            assert len(seen_orders) > 1

            tm_std = client.get(
                "/api/topics/suggestions?mode=toastmasters&preset=tm_standard&count=6",
                headers=_headers(),
            ).json()["topics"]
            tm_tt = client.get(
                "/api/topics/suggestions?mode=toastmasters&preset=tm_topics&count=6",
                headers=_headers(),
            ).json()["topics"]
            assert set(tm_std).issubset(set(CURATED_POOLS["tm_standard"]))
            assert set(tm_tt).issubset(set(CURATED_POOLS["tm_topics"]))

            gen1 = client.post(
                "/api/topics/generate",
                json={"mode": "system_design"},
                headers=_headers(),
            )
            assert gen1.status_code == 200
            assert gen1.json() == {
                "topic": "Design a streaming analytics engine",
                "source": "model",
            }

            live_holder["id"] = sid
            busy = client.post(
                "/api/topics/generate",
                json={"mode": "system_design"},
                headers=_headers(),
            )
            assert busy.status_code == 409
            assert busy.json()["code"] == "live_session"
            live_holder["id"] = None

            app.state.ready = False
            warming = client.post(
                "/api/topics/generate",
                json={"mode": "system_design"},
                headers=_headers(),
            )
            assert warming.status_code == 503
            assert warming.json()["code"] == "models_warming_up"
            app.state.ready = True

            for item in CURATED_POOLS["system_design"][:43]:
                _save_session(store, mode="system_design", title=item)
            exhausted = client.get(
                "/api/topics/suggestions?mode=system_design&count=6",
                headers=_headers(),
            )
            assert exhausted.status_code == 200
            assert len(exhausted.json()["topics"]) <= 2
    finally:
        worker.close()


def test_ws_hello_rejects_repeat_topic_and_allows_after_delete(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "data")
    worker = GpuWorker()
    llm = FakeLLM(worker)
    models = _FakeModels(worker, llm)
    modes = load_modes(DEFAULT_MODES_PATH)
    manager = WebSocketSessionManager(
        modes=modes,
        get_models=lambda: models,
        is_ready=lambda: True,
        session_store=store,
    )
    app = create_app(
        session_token=TOKEN,
        ws_manager=manager,
        session_store=store,
        get_llm=lambda: llm,
        ready=True,
    )
    try:
        sid = _save_session(
            store,
            mode="system_design",
            title="Design a distributed rate limiter",
            status="ended",
        )
        with TestClient(app, base_url=ORIGIN) as client:
            with client.websocket_connect("/ws", headers=_headers()) as ws:
                ws.send_json(
                    {
                        "type": "session.hello",
                        "mode": "new",
                        "session_mode": "system_design",
                        "topic": "Design distributed rate limiter!",
                    }
                )
                err = ws.receive_json()
                assert err["type"] == "error"
                assert err["code"] == "topic_repeat"
                assert err["recoverable"] is True
                close_msg = ws.receive()
                assert close_msg["type"] == "websocket.close"
                assert close_msg["code"] == CLOSE_TOPIC_REPEAT

            assert store.delete_session(sid) is True

            with client.websocket_connect("/ws", headers=_headers()) as ws:
                ws.send_json(
                    {
                        "type": "session.hello",
                        "mode": "new",
                        "session_mode": "system_design",
                        "topic": "Design distributed rate limiter",
                    }
                )
                welcome = ws.receive_json()
                assert welcome["type"] == "session.welcome"
                ws.send_json({"type": "session.end"})
    finally:
        worker.close()

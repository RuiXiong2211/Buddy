import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.app import create_app
from voice_agent.http.chat_api import ChatCoordinator
from voice_agent.http.middleware import SESSION_COOKIE_NAME
from voice_agent.models.fakes import FakeLLM
from voice_agent.models.protocols import ChatDelta
from voice_agent.storage import CHAT_FILENAME, SessionStore, generate_session_id, utc_iso

HOST = "127.0.0.1:8765"
ORIGIN = "http://127.0.0.1:8765"
TOKEN = "test-chat-session-token"


def _auth_headers(origin: str | None = ORIGIN) -> dict[str, str]:
    headers = {"Host": HOST, "Cookie": f"{SESSION_COOKIE_NAME}={TOKEN}"}
    if origin is not None:
        headers["Origin"] = origin
    return headers


def _seed_session(
    store: SessionStore,
    *,
    notes: str = "",
    diagram_analysis: dict[str, Any] | None = None,
    transcript: list[dict[str, Any]] | None = None,
) -> str:
    sid = generate_session_id()
    store.save_session(
        {
            "schema_version": 1,
            "id": sid,
            "mode": "system_design",
            "title": "Design a URL shortener",
            "topic": "Design a URL shortener",
            "started_at": utc_iso(),
            "ended_at": utc_iso(),
            "active_duration_ms": 180000,
            "status": "ended",
            "turns": len(transcript) if transcript is not None else 2,
            "transcript": transcript
            if transcript is not None
            else [
                {
                    "speaker": "agent",
                    "text": "How would you generate short keys?",
                    "status": "final",
                    "turn_id": 1,
                    "played_ms": 1200,
                    "at_ms": 1000,
                },
                {
                    "speaker": "user",
                    "text": "Base62 encoding over a snowflake ID generator.",
                    "status": "final",
                    "turn_id": 1,
                    "played_ms": None,
                    "at_ms": 8000,
                },
            ],
            "diagram_analysis": diagram_analysis or {"status": "none"},
        }
    )
    if notes:
        store.save_workspace(sid, notes=notes, diagram=None)
    return sid


def _parse_sse(raw: str) -> tuple[list[tuple[str, dict[str, Any]]], list[str]]:
    events: list[tuple[str, dict[str, Any]]] = []
    comments: list[str] = []
    for block in raw.split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith(":"):
                comments.append(line)
            elif line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events, comments


class _SlowDisconnectLLM:
    def __init__(self, release_after_first: asyncio.Event | None = None) -> None:
        self.cancelled = False
        self.release_after_first = release_after_first

    def render(self, messages: Sequence[Mapping[str, str]]) -> str:
        del messages
        return ""

    async def stream(
        self, messages: list[dict[str, str]], *, max_tokens: int, cancel_event: asyncio.Event
    ) -> AsyncIterator[str]:
        del messages, max_tokens, cancel_event
        if False:
            yield ""

    async def checkpoint(self) -> Any:
        return None

    async def restore(self, checkpoint: Any) -> None:
        del checkpoint

    async def prefill(self, text: str, *, cancel_event: asyncio.Event | None = None) -> None:
        del text, cancel_event

    async def reset(self) -> None:
        return None

    async def chat_stream(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        thinking: bool = True,
        max_thinking_tokens: int = 2048,
        max_tokens: int = 1200,
        temperature: float | None = None,
        cancel_event: asyncio.Event,
    ) -> AsyncIterator[ChatDelta]:
        del messages, thinking, max_thinking_tokens, max_tokens, temperature
        yield ChatDelta("thinking", "Thinking about turn 1.")
        yield ChatDelta("answer", "Partial ")
        if self.release_after_first is not None:
            self.release_after_first.set()
        for _ in range(100):
            if cancel_event.is_set():
                self.cancelled = True
                return
            await asyncio.sleep(0.02)
        yield ChatDelta("answer", "never reached")


@pytest.mark.unit
def test_chat_sse_stream_persistence_clear_and_session_delete(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "data")
    sid = _seed_session(
        store,
        notes="Stage 2 API: POST /shorten returns code.",
        diagram_analysis={"status": "done", "text": "LoadBalancer -> App -> Postgres"},
    )
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            chat_thinking="Inspecting transcript, notes, and diagram.",
            chat_answer=lambda msgs: (
                f"Saw transcript={('Base62' in msgs[1]['content'])} "
                f"notes={('POST /shorten' in msgs[1]['content'])} "
                f"diagram={('LoadBalancer -> App -> Postgres' in msgs[1]['content'])}"
            ),
        )
        app = create_app(
            session_token=TOKEN,
            session_store=store,
            get_llm=lambda: llm,
            ready=True,
        )
        client = TestClient(app)

        r_empty = client.get(f"/api/sessions/{sid}/chat", headers=_auth_headers())
        assert r_empty.status_code == 200
        assert r_empty.json() == []

        r_post = client.post(
            f"/api/sessions/{sid}/chat",
            headers=_auth_headers(),
            json={"message": "Review my notes and diagram", "thinking": True},
        )
        assert r_post.status_code == 200
        assert r_post.headers["content-type"].startswith("text/event-stream")
        events, _ = _parse_sse(r_post.text)
        names = [name for name, _ in events]
        assert "thinking" in names
        assert "answer" in names
        assert names[-1] == "done"
        assert names.index("thinking") < names.index("answer") < names.index("done")

        answer_text = "".join(data["text"] for name, data in events if name == "answer")
        assert "Saw transcript=True notes=True diagram=True" in answer_text
        done_payload = events[-1][1]
        assert done_payload["truncated"] is False
        assert done_payload["truncated_context"] is False
        assert done_payload["answer_tokens"] > 0
        assert isinstance(done_payload["thinking_ms"], int)

        r_hist = client.get(f"/api/sessions/{sid}/chat", headers=_auth_headers())
        assert r_hist.status_code == 200
        thread = r_hist.json()
        assert len(thread) == 2
        assert thread[0]["role"] == "user"
        assert thread[0]["content"] == "Review my notes and diagram"
        assert thread[1]["role"] == "assistant"
        assert thread[1]["id"] == done_payload["message_id"]
        assert "Inspecting transcript" in thread[1]["thinking"]
        assert thread[1]["truncated"] is False
        assert (store.sessions_dir / sid / CHAT_FILENAME).is_file()

        r_clear = client.delete(f"/api/sessions/{sid}/chat", headers=_auth_headers())
        assert r_clear.status_code == 204
        assert client.get(f"/api/sessions/{sid}/chat", headers=_auth_headers()).json() == []

        client.post(
            f"/api/sessions/{sid}/chat",
            headers=_auth_headers(),
            json={"message": "Another check", "thinking": False},
        )
        assert (store.sessions_dir / sid / CHAT_FILENAME).is_file()
        r_del = client.delete(f"/api/sessions/{sid}", headers=_auth_headers())
        assert r_del.status_code == 204
        assert not (store.sessions_dir / sid).exists()


@pytest.mark.unit
def test_chat_refusals_validation_and_auth(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "data")
    sid = _seed_session(store)
    missing_sid = generate_session_id()
    live_holder: dict[str, str | None] = {"live": None}

    class _DummyWs:
        @property
        def active_session_id(self) -> str | None:
            return live_holder["live"]

    coord = ChatCoordinator()
    with GpuWorker() as worker:
        llm = FakeLLM(worker)
        app = create_app(
            session_token=TOKEN,
            session_store=store,
            ws_manager=_DummyWs(),
            get_llm=lambda: llm,
            ready=False,
            chat_coordinator=coord,
        )
        client = TestClient(app)

        assert (
            client.post(
                f"/api/sessions/{sid}/chat",
                headers={"Host": HOST, "Origin": ORIGIN},
                json={"message": "hi"},
            ).status_code
            == 403
        )
        assert (
            client.post(
                f"/api/sessions/{sid}/chat",
                headers={
                    "Host": HOST,
                    "Origin": "http://evil.example",
                    "Cookie": f"{SESSION_COOKIE_NAME}={TOKEN}",
                },
                json={"message": "hi"},
            ).status_code
            == 403
        )
        assert (
            client.delete(
                f"/api/sessions/{sid}/chat",
                headers={"Host": HOST, "Origin": ORIGIN},
            ).status_code
            == 403
        )
        assert (
            client.get(
                f"/api/sessions/{sid}/chat",
                headers={"Host": HOST},
            ).status_code
            == 403
        )

        r_warm = client.post(
            f"/api/sessions/{sid}/chat",
            headers=_auth_headers(),
            json={"message": "hi"},
        )
        assert r_warm.status_code == 503
        assert r_warm.json()["code"] == "models_warming_up"

        app.state.ready = True
        live_holder["live"] = sid
        r_live = client.post(
            f"/api/sessions/{sid}/chat",
            headers=_auth_headers(),
            json={"message": "hi"},
        )
        assert r_live.status_code == 409
        assert r_live.json()["code"] == "live_session"

        live_holder["live"] = None
        busy_ev = asyncio.Event()
        assert coord.try_acquire(busy_ev)
        r_busy = client.post(
            f"/api/sessions/{sid}/chat",
            headers=_auth_headers(),
            json={"message": "hi"},
        )
        assert r_busy.status_code == 409
        assert r_busy.json()["code"] == "chat_busy"
        coord.release(busy_ev)

        assert (
            client.post(
                f"/api/sessions/{missing_sid}/chat",
                headers=_auth_headers(),
                json={"message": "hi"},
            ).status_code
            == 404
        )
        assert (
            client.get(f"/api/sessions/{missing_sid}/chat", headers=_auth_headers()).status_code
            == 404
        )
        assert (
            client.delete(f"/api/sessions/{missing_sid}/chat", headers=_auth_headers()).status_code
            == 404
        )

        assert (
            client.post(
                f"/api/sessions/{sid}/chat",
                headers=_auth_headers(),
                json={"message": "   "},
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/sessions/{sid}/chat",
                headers=_auth_headers(),
                json={"message": "a" * 4001},
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/sessions/{sid}/chat",
                headers=_auth_headers(),
                json={"message": "hi", "thinking": "yes"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/sessions/bad..id/chat",
                headers=_auth_headers(),
                json={"message": "hi"},
            ).status_code
            == 400
        )


@pytest.mark.unit
def test_chat_context_truncation_flag_and_keepalive_and_disconnect_partial(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "data")
    long_transcript = [
        {
            "speaker": "user" if i % 2 else "agent",
            "text": f"Long turn {i} discussing distributed caches and consistent hashing.",
            "status": "final",
            "turn_id": i,
            "played_ms": None,
            "at_ms": i * 1000,
        }
        for i in range(1, 20)
    ]
    sid = _seed_session(store, transcript=long_transcript)

    with GpuWorker() as worker:
        slow_fake = FakeLLM(worker, first_token_delay_s=0.06, chat_thinking="t", chat_answer="ok")
        app_trim = create_app(
            session_token=TOKEN,
            session_store=store,
            get_llm=lambda: slow_fake,
            ready=True,
            chat_keepalive_s=0.02,
            chat_token_budget=300,
        )
        client = TestClient(app_trim)
        resp = client.post(
            f"/api/sessions/{sid}/chat",
            headers=_auth_headers(),
            json={"message": "Summarize"},
        )
        assert resp.status_code == 200
        events, comments = _parse_sse(resp.text)
        assert any(": keepalive" in c for c in comments)
        assert events[-1][0] == "done"
        assert events[-1][1]["truncated_context"] is True

    sid2 = _seed_session(store)
    slow_llm = _SlowDisconnectLLM()
    app_disc = create_app(
        session_token=TOKEN,
        session_store=store,
        get_llm=lambda: slow_llm,
        ready=True,
    )

    async def run_disconnect() -> None:
        body = json.dumps({"message": "Interrupt me"}).encode("utf-8")
        body_sent = False
        disconnect_now = asyncio.Event()
        received_chunks: list[bytes] = []

        async def receive() -> dict[str, Any]:
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnect_now.wait()
            return {"type": "http.disconnect"}

        async def send(message: Mapping[str, Any]) -> None:
            if message.get("type") == "http.response.body":
                chunk = bytes(message.get("body", b""))
                if chunk:
                    received_chunks.append(chunk)
                    if b"event: answer" in chunk:
                        disconnect_now.set()

        scope: dict[str, Any] = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": f"/api/sessions/{sid2}/chat",
            "raw_path": f"/api/sessions/{sid2}/chat".encode(),
            "query_string": b"",
            "headers": [
                (b"host", HOST.encode()),
                (b"origin", ORIGIN.encode()),
                (b"cookie", f"{SESSION_COOKIE_NAME}={TOKEN}".encode()),
                (b"content-type", b"application/json"),
            ],
            "client": ("127.0.0.1", 50000),
            "server": ("127.0.0.1", 8765),
        }
        await app_disc(scope, receive, send)
        assert any(b"event: answer" in c for c in received_chunks)

    asyncio.run(run_disconnect())

    client2 = TestClient(app_disc)
    hist = client2.get(f"/api/sessions/{sid2}/chat", headers=_auth_headers()).json()
    assert slow_llm.cancelled is True
    assert len(hist) == 2
    assert hist[0]["content"] == "Interrupt me"
    assert hist[1]["role"] == "assistant"
    assert hist[1]["truncated"] is True
    assert "Partial" in hist[1]["content"]
    assert "Thinking about turn 1." in (hist[1]["thinking"] or "")

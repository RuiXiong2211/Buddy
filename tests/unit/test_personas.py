import asyncio
import io
import wave
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from voice_agent.app_main import ModelBundle, create_server_app
from voice_agent.config.modes import DEFAULT_MODES_PATH, load_modes, load_personas
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.chat_api import ChatCoordinator
from voice_agent.http.personas_api import pcm16_to_wav, preview_filename
from voice_agent.http.ws import CLOSE_PROTOCOL_ERROR
from voice_agent.http.ws_session import mode_with_persona_and_topic, mode_with_topic
from voice_agent.models.fakes import FakeFinalSTT, FakeLLM, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.models.kokoro_tts import KokoroTTS
from voice_agent.protocol.codec import MSG_AUDIO_UP, AudioFrame, decode_frame, encode_frame
from voice_agent.storage.sessions import SessionStore

pytestmark = pytest.mark.unit

ORIGIN = "http://127.0.0.1:8765"
HOST = "127.0.0.1:8765"
TOKEN = "test-persona-token"
AUTH_HEADERS = {"Host": HOST, "Origin": ORIGIN, "Cookie": f"va_session={TOKEN}"}


def _write_yaml(tmp_path: Path, data: dict[str, Any]) -> Path:
    path = tmp_path / "modes.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def _valid_personas() -> list[dict[str, Any]]:
    return [
        {
            "id": "neutral",
            "label": "Neutral",
            "description": "Even and clear.",
            "style_prompt": "",
            "voice": "af_heart",
            "speed": 1.0,
        },
        {
            "id": "strict",
            "label": "Strict",
            "description": "Demanding.",
            "style_prompt": "Be terse and push for numbers.",
            "voice": "bm_george",
            "speed": 1.05,
        },
    ]


def _make_bundle(
    *,
    available_voices: tuple[str, ...] | None = None,
    responses: tuple[str, ...] = (
        "Today we design a cache. How do you begin?",
        "Be specific about throughput. What is your peak QPS?",
        "Let us continue after your interruption. How do you shard?",
    ),
) -> tuple[ModelBundle, FakeLLM, FakeTTS]:
    worker = GpuWorker()
    vad = FakeVAD(probabilities=[0.9] * 6 + [0.1] * 25 + [0.9] * 6 + [0.1] * 25)
    llm = FakeLLM(worker, responses=responses)
    tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=2, available_voices=available_voices)
    bundle = ModelBundle(
        worker=worker,
        vad=vad,
        streaming_stt=FakeStreamingSTT(worker, words=("redis", "cache")),
        final_stt=FakeFinalSTT(worker, transcripts=("We start with Redis.", "Let us shard it.")),
        llm=llm,
        tts=tts,
    )
    return bundle, llm, tts


def _receive_and_ack_turn(ws: Any) -> dict[str, Any]:
    last_audio_seq = 0
    turn_id = 0
    while True:
        msg = ws.receive()
        if msg.get("bytes") is not None:
            frame = decode_frame(msg["bytes"])
            turn_id = frame.turn_id
            if frame.flags & 0x01:
                ws.send_json(
                    {
                        "type": "tts.playback_ack",
                        "turn_id": turn_id,
                        "played_ms": max(1, frame.ts_ms),
                        "last_chunk_idx": frame.seq,
                    }
                )
            else:
                last_audio_seq = frame.seq
        elif msg.get("text") is not None:
            import json

            ev = json.loads(msg["text"])
            if ev.get("type") == "transcript.final" and ev.get("speaker") == "agent":
                return {"final": ev, "turn_id": turn_id, "last_audio_seq": last_audio_seq}


def test_shipped_personas_load_and_neutral_prompt_is_byte_identical() -> None:
    modes = load_modes(DEFAULT_MODES_PATH)
    personas = load_personas(DEFAULT_MODES_PATH)
    assert set(personas.keys()) == {"neutral", "strict", "encouraging"}
    voices = {p.voice for p in personas.values()}
    assert len(voices) == 3
    assert personas["neutral"].voice == "af_heart"
    assert personas["neutral"].style_prompt == ""
    assert personas["strict"].style_prompt != ""
    assert personas["encouraging"].style_prompt != ""

    sd = modes["system_design"]
    assert (
        mode_with_persona_and_topic(sd, personas["neutral"], "Design a URL shortener").system_prompt
        == mode_with_topic(sd, "Design a URL shortener").system_prompt
    )
    strict_prompt = mode_with_persona_and_topic(
        sd, personas["strict"], "Design a URL shortener"
    ).system_prompt
    assert strict_prompt.startswith(sd.system_prompt + "\n\n" + personas["strict"].style_prompt)
    assert strict_prompt.endswith("\n\nInterview topic: Design a URL shortener")


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.pop("personas"),
        lambda d: d.__setitem__("personas", []),
        lambda d: d["personas"].append(dict(d["personas"][0])),
        lambda d: d["personas"][1].pop("label"),
        lambda d: d["personas"][1].pop("description"),
        lambda d: d["personas"][1].pop("voice"),
        lambda d: d["personas"][1].__setitem__("style_prompt", ""),
        lambda d: d["personas"][1].__setitem__("style_prompt", 123),
        lambda d: d["personas"][1].__setitem__("speed", 0),
        lambda d: d["personas"][1].__setitem__("speed", True),
        lambda d: d["personas"].pop(0),
    ],
)
def test_persona_schema_rejects_missing_duplicate_and_bad_fields(
    tmp_path: Path, mutator: Any
) -> None:
    data: dict[str, Any] = {"modes": {}, "personas": _valid_personas()}
    mutator(data)
    path = _write_yaml(tmp_path, data)
    with pytest.raises(ValueError):
        load_personas(path)


def test_kokoro_tts_per_call_voice_speed_lang_code_and_has_voice(tmp_path: Path) -> None:
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "af_heart.safetensors").write_bytes(b"ok")
    (voices_dir / "bm_george.safetensors").write_bytes(b"ok")

    seen: list[dict[str, Any]] = []

    class _StubModel:
        def generate(self, **kwargs: Any) -> Any:
            seen.append(kwargs)
            yield [0.1, -0.1, 0.2, -0.2]

    async def _run() -> None:
        worker = GpuWorker()
        try:
            tts = KokoroTTS(worker, model=_StubModel(), model_path=tmp_path)
            assert tts.has_voice("af_heart") is True
            assert tts.has_voice("bm_george") is True
            assert tts.has_voice("bf_missing") is False

            cancel = asyncio.Event()
            chunks = [
                c
                async for c in tts.synthesize(
                    "Be specific.", cancel_event=cancel, voice="bm_george", speed=1.05
                )
            ]
            assert chunks
            assert seen == [
                {
                    "text": "Be specific.",
                    "voice": "bm_george",
                    "speed": 1.05,
                    "lang_code": "b",
                }
            ]
        finally:
            worker.close()

    asyncio.run(_run())


def test_ws_persona_prompt_voice_speed_persistence_reconnect_and_rejection(
    tmp_path: Path,
) -> None:
    bundle, llm, tts = _make_bundle()
    personas = load_personas(DEFAULT_MODES_PATH)
    app = create_server_app(
        models_factory=lambda: asyncio.sleep(0, result=bundle),
        session_token=TOKEN,
        data_dir=tmp_path / "data",
        latency_log_path=tmp_path / "turns.jsonl",
        grace_timeout_s=5.0,
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers=AUTH_HEADERS) as ws:
            ws.send_json({"type": "session.hello", "mode": "system_design", "persona": "bogus"})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "invalid_persona"
            assert err["recoverable"] is True
            close_msg = ws.receive()
            assert close_msg["type"] == "websocket.close"
            assert close_msg["code"] == CLOSE_PROTOCOL_ERROR

        with client.websocket_connect("/ws", headers=AUTH_HEADERS) as ws:
            ws.send_json(
                {
                    "type": "session.hello",
                    "mode": "system_design",
                    "persona": "strict",
                    "topic": "Design a distributed cache",
                }
            )
            welcome = ws.receive_json()
            assert welcome["type"] == "session.welcome"
            assert welcome["persona"] == "strict"
            session_id = welcome["session_id"]

            _receive_and_ack_turn(ws)
            assert len(llm.calls) == 1
            opening_sys = llm.calls[0][0]["content"]
            assert personas["strict"].style_prompt in opening_sys
            assert opening_sys.endswith("Interview topic: Design a distributed cache")
            assert tts.voice_calls
            assert all(
                v == personas["strict"].voice and s == personas["strict"].speed
                for _t, v, s in tts.voice_calls
            )

            pcm = b"\x00\x00" * 320
            for seq in range(1, 51):
                ws.send_bytes(
                    encode_frame(
                        AudioFrame(
                            msg_type=MSG_AUDIO_UP,
                            flags=0,
                            turn_id=0,
                            seq=seq,
                            ts_ms=seq * 20,
                            pcm=pcm,
                        )
                    )
                )
            _receive_and_ack_turn(ws)
            assert len(llm.calls) == 2
            assert llm.calls[1][0]["content"] == opening_sys

            ws.send_json({"type": "session.pause", "ctrl_seq": 1})
            while True:
                ev = ws.receive_json()
                if ev.get("type") == "session.state" and ev.get("state") == "paused":
                    break

        with client.websocket_connect("/ws", headers=AUTH_HEADERS) as ws:
            ws.send_json(
                {
                    "type": "session.hello",
                    "mode": "resume",
                    "session_id": session_id,
                }
            )
            welcome2 = ws.receive_json()
            assert welcome2["type"] == "session.welcome"
            assert welcome2["persona"] == "strict"
            ws.send_json({"type": "session.resume", "ctrl_seq": 2})
            while True:
                ev = ws.receive_json()
                if ev.get("type") == "session.state" and ev.get("state") == "active_listening":
                    break

            for seq in range(60, 110):
                ws.send_bytes(
                    encode_frame(
                        AudioFrame(
                            msg_type=MSG_AUDIO_UP,
                            flags=0,
                            turn_id=0,
                            seq=seq,
                            ts_ms=seq * 20,
                            pcm=pcm,
                        )
                    )
                )
            _receive_and_ack_turn(ws)
            assert len(llm.calls) == 3
            assert llm.calls[2][0]["content"] == opening_sys
            assert all(
                v == personas["strict"].voice and s == personas["strict"].speed
                for _t, v, s in tts.voice_calls
            )
            ws.send_json({"type": "session.end", "ctrl_seq": 3})

        list_resp = client.get("/api/sessions", headers=AUTH_HEADERS)
        assert list_resp.status_code == 200
        items = list_resp.json()
        assert len(items) == 1
        assert items[0]["persona"] == "strict"

        detail_resp = client.get(f"/api/sessions/{session_id}", headers=AUTH_HEADERS)
        assert detail_resp.status_code == 200
        assert detail_resp.json()["persona"] == "strict"

        store = SessionStore(tmp_path / "data")
        legacy_id = "20261210T010203Z-legacy"
        store.save_session(
            {
                "schema_version": 1,
                "id": legacy_id,
                "mode": "system_design",
                "title": "Legacy session",
                "topic": "Legacy session",
                "started_at": "2026-12-10T01:02:03Z",
                "ended_at": "2026-12-10T01:05:03Z",
                "active_duration_ms": 180000,
                "status": "ended",
                "turns": 0,
                "transcript": [],
                "diagram_analysis": {"status": "none"},
            }
        )
        legacy_detail = client.get(f"/api/sessions/{legacy_id}", headers=AUTH_HEADERS)
        assert legacy_detail.status_code == 200
        assert "persona" not in legacy_detail.json()


def test_ws_neutral_default_and_missing_voice_failure(tmp_path: Path) -> None:
    bundle, llm, tts = _make_bundle(available_voices=("af_heart",))
    personas = load_personas(DEFAULT_MODES_PATH)
    app = create_server_app(
        models_factory=lambda: asyncio.sleep(0, result=bundle),
        session_token=TOKEN,
        data_dir=tmp_path / "data",
        latency_log_path=tmp_path / "turns.jsonl",
    )

    with TestClient(app) as client:
        with client.websocket_connect("/ws", headers=AUTH_HEADERS) as ws:
            ws.send_json({"type": "session.hello", "mode": "system_design", "persona": "strict"})
            err = ws.receive_json()
            assert err["type"] == "error"
            assert err["code"] == "voice_unavailable"
            assert err["recoverable"] is True
            close_msg = ws.receive()
            assert close_msg["type"] == "websocket.close"
            assert close_msg["code"] == CLOSE_PROTOCOL_ERROR

        with client.websocket_connect("/ws", headers=AUTH_HEADERS) as ws:
            ws.send_json({"type": "session.hello", "mode": "system_design"})
            welcome = ws.receive_json()
            assert welcome["persona"] == "neutral"
            _receive_and_ack_turn(ws)
            sys_prompt = llm.calls[0][0]["content"]
            assert personas["strict"].style_prompt not in sys_prompt
            assert personas["encouraging"].style_prompt not in sys_prompt
            assert all(v == "af_heart" and s == 1.0 for _t, v, s in tts.voice_calls)
            ws.send_json({"type": "session.end", "ctrl_seq": 1})


def test_persona_preview_endpoint_auth_status_codes_and_wav_header(tmp_path: Path) -> None:
    bundle, _llm, tts = _make_bundle()
    personas = load_personas(DEFAULT_MODES_PATH)
    app = create_server_app(
        models_factory=lambda: asyncio.sleep(0, result=bundle),
        session_token=TOKEN,
        data_dir=tmp_path / "data",
        latency_log_path=tmp_path / "turns.jsonl",
        preview_dir=None,
    )

    with TestClient(app) as client:
        unauth = client.post("/api/personas/strict/preview", headers={"Host": HOST})
        assert unauth.status_code == 403

        unknown = client.post("/api/personas/unknown/preview", headers=AUTH_HEADERS)
        assert unknown.status_code == 404

        ok = client.post("/api/personas/encouraging/preview", headers=AUTH_HEADERS)
        assert ok.status_code == 200
        assert ok.headers["content-type"].startswith("audio/wav")
        with wave.open(io.BytesIO(ok.content), "rb") as wav:
            assert wav.getnchannels() == 1
            assert wav.getsampwidth() == 2
            assert wav.getframerate() == 24000
            assert wav.getnframes() > 0
        assert tts.voice_calls[-1][1] == personas["encouraging"].voice
        assert tts.voice_calls[-1][2] == personas["encouraging"].speed

        app.state.ready = False
        warming = client.post("/api/personas/neutral/preview", headers=AUTH_HEADERS)
        assert warming.status_code == 503
        app.state.ready = True

        with client.websocket_connect("/ws", headers=AUTH_HEADERS) as ws:
            ws.send_json({"type": "session.hello", "mode": "toastmasters"})
            ws.receive_json()
            busy_live = client.post("/api/personas/neutral/preview", headers=AUTH_HEADERS)
            assert busy_live.status_code == 409
            ws.send_json({"type": "session.end", "ctrl_seq": 1})

    busy_coord = ChatCoordinator()
    held = asyncio.Event()
    assert busy_coord.try_acquire(held)
    bundle2, _llm2, _tts2 = _make_bundle()
    from voice_agent.http.app import create_app

    app2 = create_app(
        session_token=TOKEN,
        session_store=SessionStore(tmp_path / "data2"),
        get_tts=lambda: bundle2.tts,
        ready=True,
        chat_coordinator=busy_coord,
        preview_dir=None,
    )
    with TestClient(app2) as client2:
        busy_resp = client2.post("/api/personas/strict/preview", headers=AUTH_HEADERS)
        assert busy_resp.status_code == 409
        assert busy_resp.json()["code"] == "chat_busy"
    busy_coord.release(held)
    bundle2.close()


def test_persona_preview_returns_prerendered_wav_when_not_ready(tmp_path: Path) -> None:
    from voice_agent.http.app import create_app

    personas = load_personas(DEFAULT_MODES_PATH)
    preview_dir = tmp_path / "previews"
    preview_dir.mkdir()
    expected_wav = pcm16_to_wav(b"\x01\x02" * 400)
    (preview_dir / preview_filename(personas["neutral"])).write_bytes(expected_wav)

    app = create_app(
        session_token=TOKEN,
        session_store=SessionStore(tmp_path / "data"),
        get_tts=lambda: None,
        ready=False,
        preview_dir=preview_dir,
    )
    with TestClient(app) as client:
        resp = client.post("/api/personas/neutral/preview", headers=AUTH_HEADERS)
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("audio/wav")
        assert resp.content == expected_wav

        fallback = client.post("/api/personas/strict/preview", headers=AUTH_HEADERS)
        assert fallback.status_code == 503


def test_persona_voice_and_speed_reach_tts_on_opening_normal_and_after_barge_in() -> None:
    from voice_agent.session.controller import TurnController

    modes = load_modes(DEFAULT_MODES_PATH)
    personas = load_personas(DEFAULT_MODES_PATH)
    strict = personas["strict"]
    mode = mode_with_persona_and_topic(modes["system_design"], strict, "Design a queue")

    async def _run() -> None:
        worker = GpuWorker()
        try:
            llm = FakeLLM(
                worker,
                responses=(
                    "Welcome to the interview. How do you start?",
                    "First long clause to interrupt. Second clause never heard.",
                    "Post barge in reply. What is your latency target?",
                ),
            )
            tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=4, chunk_delay_s=0.01)
            ctrl = TurnController(
                mode=mode,
                vad=FakeVAD(),
                streaming_stt=FakeStreamingSTT(worker),
                final_stt=FakeFinalSTT(worker),
                llm=llm,
                tts=tts,
            )
            await ctrl.start()

            opening_task = ctrl.start_opening_turn()
            assert opening_task is not None
            await asyncio.sleep(0.05)
            ctrl.submit_playback_ack(1, 5000, end_of_turn=True)
            await opening_task
            after_opening = len(tts.voice_calls)
            assert after_opening >= 1

            barge_task = ctrl.start_assistant_turn("I would start with a queue.")
            await asyncio.sleep(0.05)
            await ctrl.trigger_barge_in()
            await barge_task
            after_barge = len(tts.voice_calls)
            assert after_barge > after_opening

            normal_task = ctrl.start_assistant_turn("Let me clarify the latency.")
            await asyncio.sleep(0.05)
            ctrl.submit_playback_ack(ctrl.turn_id, 5000, end_of_turn=True)
            await normal_task
            assert len(tts.voice_calls) > after_barge

            assert all(v == strict.voice and s == strict.speed for _t, v, s in tts.voice_calls)
            await ctrl.close()
        finally:
            worker.close()

    asyncio.run(_run())

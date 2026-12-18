import asyncio
import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from voice_agent.app_main import ModelBundle
from voice_agent.config import load_modes, load_personas
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http.app import create_app
from voice_agent.http.ws import WebSocketSessionManager
from voice_agent.models.fakes import FakeFinalSTT, FakeLLM, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.protocol.codec import (
    FLAG_END_OF_TURN,
    MSG_AUDIO_UP,
    AudioFrame,
    decode_frame,
    encode_frame,
)
from voice_agent.session.controller import TurnController
from voice_agent.session.turn_context import build_spoken_evaluation_instruction
from voice_agent.storage import SessionStore

BASE_URL = "http://127.0.0.1:8765"
WS_HEADERS = {
    "Host": "127.0.0.1:8765",
    "Origin": BASE_URL,
    "Cookie": "va_session=tok",
}


def _send_audio_frames(ws, count: int) -> None:
    pcm = b"\x00\x01" * 512
    for seq in range(1, count + 1):
        frame = AudioFrame(
            msg_type=MSG_AUDIO_UP,
            flags=0,
            turn_id=0,
            seq=seq,
            ts_ms=seq * 32,
            pcm=pcm,
        )
        ws.send_bytes(encode_frame(frame))


def _receive_eval_turn(ws, *, ack: bool = True) -> tuple[list[dict], list[AudioFrame]]:
    events: list[dict] = []
    frames: list[AudioFrame] = []
    for _ in range(120):
        raw = ws.receive()
        if raw.get("bytes") is not None:
            frame = decode_frame(raw["bytes"])
            frames.append(frame)
            if ack and (frame.flags & FLAG_END_OF_TURN):
                ws.send_json(
                    {
                        "type": "tts.playback_ack",
                        "ctrl_seq": 2,
                        "turn_id": frame.turn_id,
                        "played_ms": frame.ts_ms,
                        "last_chunk_idx": frame.seq,
                    }
                )
            continue
        ev = json.loads(raw["text"])
        events.append(ev)
        if ev.get("type") == "session.state" and ev.get("state") == "active_listening":
            if any(
                e.get("type") == "transcript.final" and e.get("speaker") == "agent" for e in events
            ):
                break
    return events, frames


@pytest.mark.unit
def test_spoken_eval_full_flow_persona_voice_idempotent_and_ephemeral_absent(
    tmp_path: Path,
) -> None:
    store = SessionStore(tmp_path)
    personas = load_personas()
    strict = personas["strict"]
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=["Strong opening. Watch your fillers. Great closing."],
        )
        tts = FakeTTS(worker)
        bundle = ModelBundle(
            worker=worker,
            vad=FakeVAD([0.9] * 6 + [0.05] * 40),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(
                worker,
                transcripts=("Uh good evening everyone you know we built a fast service.",),
            ),
            llm=llm,
            tts=tts,
        )
        manager = WebSocketSessionManager(
            modes=load_modes(),
            get_models=lambda: bundle,
            session_store=store,
            personas=personas,
        )
        app = create_app(ws_manager=manager, ready=True, session_token="tok", session_store=store)
        with TestClient(app, base_url=BASE_URL) as client:
            with client.websocket_connect("/ws", headers=WS_HEADERS) as ws:
                ws.send_json(
                    {
                        "type": "session.hello",
                        "mode": "new",
                        "session_mode": "toastmasters",
                        "persona": "strict",
                        "mode_config": {
                            "preset": "tm_topics",
                            "target_min_s": 60,
                            "target_max_s": 120,
                        },
                    }
                )
                sid = ws.receive_json()["session_id"]
                assert ws.receive_json()["state"] == "active_listening"

                _send_audio_frames(ws, 40)
                ws.send_json({"type": "toastmasters.finish_speech", "ctrl_seq": 1})
                events, frames = _receive_eval_turn(ws, ack=True)

                metrics_events = [e for e in events if e.get("type") == "speech.metrics"]
                assert len(metrics_events) == 1
                metrics = metrics_events[0]["metrics"]
                assert metrics["total_words"] == 11
                assert metrics["filler_total"] == 2
                assert metrics["target_window"] == {"min_s": 60, "max_s": 120}
                assert metrics["long_pauses"] == 0
                assert metrics["pauses_measured"] is True
                assert metrics["pause_positions_ms"] == []
                assert metrics["lead_in_s"] is not None
                assert metrics["trailing_s"] is not None
                assert frames

                ws.send_json({"type": "toastmasters.finish_speech", "ctrl_seq": 3})
                second = ws.receive_json()
                assert second["type"] == "info"
                assert second["code"] == "eval_already_given"

                ws.send_json({"type": "session.end", "ctrl_seq": 4})
                assert ws.receive_json()["state"] == "ended"

        assert len(llm.calls) == 1
        sent_messages = llm.calls[0]
        assert "Delivery metrics:" in sent_messages[-1]["content"]
        assert "Words: 11" in sent_messages[-1]["content"]
        assert "total_words" not in sent_messages[-1]["content"]
        assert tts.voice_calls
        assert all(v == strict.voice and s == strict.speed for _, v, s in tts.voice_calls)

        rec = store.get_session(sid)
        assert rec is not None
        assert rec["speech_eval_delivered"] is True
        assert rec["metrics"]["total_words"] == 11
        assert len(rec["transcript"]) == 2
        assert rec["transcript"][0]["speaker"] == "user"
        assert rec["transcript"][1]["speaker"] == "agent"
        for entry in rec["transcript"]:
            assert "Delivery metrics:" not in entry["text"]


@pytest.mark.unit
async def test_spoken_eval_cancel_mid_delivery_commits_heard_prefix_without_delivered_flag() -> (
    None
):
    modes = load_modes()
    delivered = [False]

    async def mark_delivered() -> None:
        delivered[0] = True

    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=[
                "First sentence is commendation. Second sentence is recommendation. "
                "Third sentence is closing."
            ],
        )
        tts = FakeTTS(worker, chunk_ms=40, chunks_per_word=4, chunk_delay_s=0.01)
        now = [0.0]
        ctrl = TurnController(
            mode=modes["toastmasters"],
            vad=FakeVAD([0.05] * 20),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=lambda: now[0],
        )
        await ctrl.start()
        await ctrl._conversation.commit_user("Hello world from the stage.", turn_id=0)
        instruction = build_spoken_evaluation_instruction(
            {"total_words": 5, "words_per_minute": 100}
        )
        task = ctrl.start_evaluation_turn(instruction, max_tokens=300, on_delivered=mark_delivered)
        assert task is not None
        for _ in range(50):
            if ctrl.audio_down:
                break
            await asyncio.sleep(0.01)
        assert ctrl.audio_down
        now[0] += 0.25
        ctrl.submit_playback_ack(ctrl.audio_down[0].turn_id, played_ms=250)
        await ctrl.trigger_barge_in()
        await ctrl.wait_for_turn()

        assert delivered[0] is False
        agent_utts = [u for u in ctrl.utterances if u.speaker == "agent"]
        assert len(agent_utts) == 1
        assert agent_utts[0].status == "interrupted"
        assert agent_utts[0].text
        assert all("Delivery metrics:" not in h["content"] for h in ctrl.history)
        await ctrl.close()

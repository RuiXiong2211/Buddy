import asyncio
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from voice_agent.config import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.fakes import FakeFinalSTT, FakeLLM, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.session.controller import OPENING_USER_PROMPT, TurnController
from voice_agent.storage import SessionRecorder, SessionStore

pytestmark = pytest.mark.unit


class FakeClock:
    def __init__(self, now: float = 0.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, delta_s: float) -> None:
        self.now += delta_s


async def test_recorder_commits_turns_interrupted_and_status_without_partials_or_ephemeral(
    tmp_path,
):
    store = SessionStore(tmp_path)
    sid = "20261210T120000Z-rec001"
    clock = FakeClock()
    now_t = [datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)]

    def next_utc() -> datetime:
        current = now_t[0]
        now_t[0] = current + timedelta(seconds=5)
        return current

    with GpuWorker() as worker:
        mode = load_modes()["system_design"]
        llm = FakeLLM(
            worker,
            responses=(
                "Let us design a distributed cache. Where do you start?",
                "First sentence about partitioning. Second sentence about replication.",
            ),
        )
        tts = FakeTTS(worker, chunk_ms=20, chunks_per_word=2)
        controller_holder: list[TurnController] = []

        recorder = SessionRecorder(
            store=store,
            session_id=sid,
            mode="system_design",
            topic="Distributed cache",
            get_elapsed_ms=lambda: controller_holder[0].timekeeper.elapsed_ms,
            now_utc=next_utc,
        )

        async def on_event(ev: dict[str, Any]) -> None:
            enriched = dict(ev)
            if enriched.get("type") == "transcript.final":
                enriched["session_start_ms"] = controller_holder[0].timekeeper.elapsed_ms
            if enriched.get("type") == "tts.stop" and enriched.get("turn_id") == 2:
                controller_holder[0].submit_playback_ack(2, 120, 3)
            await recorder.handle_event(enriched)

        def on_audio(frame: Any) -> None:
            if frame.end_of_turn and frame.turn_id == 1:
                clock.advance(0.2)
                controller_holder[0].submit_playback_ack(
                    frame.turn_id, frame.ts_ms, frame.seq, end_of_turn=True
                )

        ctrl = TurnController(
            mode=mode,
            vad=FakeVAD([0.1]),
            streaming_stt=FakeStreamingSTT(worker),
            final_stt=FakeFinalSTT(worker),
            llm=llm,
            tts=tts,
            clock=clock,
            on_event=on_event,
            on_audio_down=on_audio,
        )
        controller_holder.append(ctrl)

        await recorder.start()
        on_disk_init = store.get_session(sid)
        assert on_disk_init is not None
        assert on_disk_init["status"] == "in_progress"
        assert on_disk_init["title"] == "Distributed cache"
        assert on_disk_init["ended_at"] is None
        assert on_disk_init["turns"] == 0
        assert on_disk_init["diagram_analysis"] == {"status": "none"}

        await ctrl.start()
        opening_task = ctrl.start_opening_turn()
        assert opening_task is not None
        await opening_task

        await recorder.handle_event(
            {"type": "transcript.partial", "speaker": "agent", "text": "partial ignored"}
        )
        await recorder.handle_event(
            {"type": "transcript.partial", "speaker": "user", "text": "user partial ignored"}
        )

        clock.advance(1.0)
        turn2_task = ctrl.start_assistant_turn("Start with consistent hashing.")
        while not any(f.turn_id == 2 and f.end_of_turn for f in ctrl.audio_down):
            if turn2_task.done():
                break
            await asyncio.sleep(0.005)
        clock.advance(0.15)
        await ctrl.trigger_barge_in()
        await turn2_task

        await ctrl.pause()
        paused = store.get_session(sid)
        assert paused is not None
        assert paused["status"] == "paused"

        await ctrl.resume()
        resumed = store.get_session(sid)
        assert resumed is not None
        assert resumed["status"] == "in_progress"

        await ctrl.disconnect()
        grace = store.get_session(sid)
        assert grace is not None
        assert grace["status"] == "in_progress"

        await ctrl.reconnect()
        clock.advance(2.5)
        await ctrl.end()

        final = store.get_session(sid)
        assert final is not None
        assert final["status"] == "ended"
        assert final["ended_at"] is not None
        assert final["active_duration_ms"] >= 3000
        assert final["turns"] == 3
        transcript = final["transcript"]
        assert len(transcript) == 3
        assert all(OPENING_USER_PROMPT not in item["text"] for item in transcript)
        assert all("partial ignored" not in item["text"] for item in transcript)

        assert transcript[0]["speaker"] == "agent"
        assert transcript[0]["status"] == "final"
        assert transcript[0]["turn_id"] == 1
        assert transcript[0]["played_ms"] > 0

        assert transcript[1]["speaker"] == "user"
        assert transcript[1]["text"] == "Start with consistent hashing."
        assert transcript[1]["status"] == "final"
        assert transcript[1]["played_ms"] is None

        assert transcript[2]["speaker"] == "agent"
        assert transcript[2]["status"] == "interrupted"
        assert transcript[2]["turn_id"] == 2
        assert transcript[2]["played_ms"] == 120


async def test_recorder_save_failure_warns_once_does_not_break_session_and_retries(
    tmp_path, monkeypatch, caplog
):
    store = SessionStore(tmp_path)
    sid = "20261210T120500Z-fail01"
    warnings: list[dict[str, Any]] = []

    async def on_warning(payload: dict[str, Any]) -> None:
        warnings.append(payload)

    recorder = SessionRecorder(
        store=store,
        session_id=sid,
        mode="toastmasters",
        topic="",
        get_elapsed_ms=lambda: 1000,
        on_warning=on_warning,
    )

    real_save = store.save_session
    fail_calls = [0]

    def flaky_save(record: Any) -> None:
        fail_calls[0] += 1
        if fail_calls[0] <= 2:
            raise OSError("disk full")
        real_save(record)

    monkeypatch.setattr(store, "save_session", flaky_save)

    with caplog.at_level(logging.ERROR, logger="voice_agent.storage.recorder"):
        await recorder.start()
        await recorder.handle_event(
            {
                "type": "transcript.final",
                "speaker": "user",
                "text": "First sentence while disk full.",
                "status": "final",
                "turn_id": 0,
                "session_start_ms": 500,
            }
        )
        assert len(warnings) == 1
        assert warnings[0]["type"] == "warning"
        assert warnings[0]["code"] == "save_failed"
        assert warnings[0]["recoverable"] is True
        assert store.get_session(sid) is None

        await recorder.handle_event(
            {
                "type": "transcript.final",
                "speaker": "user",
                "text": "Second sentence after disk recovers.",
                "status": "final",
                "turn_id": 0,
                "session_start_ms": 1500,
            }
        )

    assert len(warnings) == 1
    saved = store.get_session(sid)
    assert saved is not None
    assert saved["title"] == "Toastmasters speech"
    assert saved["turns"] == 2
    assert [t["text"] for t in saved["transcript"]] == [
        "First sentence while disk full.",
        "Second sentence after disk recovers.",
    ]

import asyncio
import logging
from typing import Any

import pytest

from tests.unit.test_resume import (
    SGOOD,
    chat_bundle,
    hello_resume,
    is_restoring,
    live_app,
    paused_record,
    receive_json_until,
    wait_released,
)
from tests.unit.test_ws import receive_until_state
from voice_agent.chat.prompt import build_chat_prompt
from voice_agent.config import load_modes
from voice_agent.gpu_worker import GpuWorker
from voice_agent.http import ws_resume
from voice_agent.models.fakes import FakeFinalSTT, FakeLLM, FakeStreamingSTT, FakeTTS, FakeVAD
from voice_agent.scoring.prompt import build_scorecard_prompt, build_written_eval_prompt
from voice_agent.session.controller import TurnController, WatchdogConfig
from voice_agent.session.rehydrate import SUMMARY_PREFIX, TRIMMED_NOTE
from voice_agent.session.summary import (
    SUMMARY_MAX_TOKENS,
    ContextSummary,
    build_summary_messages,
    summarize_turns,
)
from voice_agent.storage import SessionStore

pytestmark = pytest.mark.unit


def _long_turns(count: int = 20) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for idx in range(1, count + 1):
        speaker = "agent" if idx % 2 else "user"
        turns.append(
            {
                "speaker": speaker,
                "text": f"Turn number {idx} with constraint {idx * 10}ms. " * 18,
                "status": "final",
                "turn_id": idx,
                "played_ms": 100 if speaker == "agent" else None,
                "at_ms": idx * 1000,
            }
        )
    return turns


def _make_controller(
    worker: GpuWorker,
    *,
    llm: FakeLLM,
    vad_probs: list[float] | None = None,
    context_token_cap: int = 400,
    on_context_summary: Any = None,
    summary_timeout_s: float = 5.0,
) -> TurnController:
    mode = load_modes()["system_design"]
    return TurnController(
        mode=mode,
        vad=FakeVAD(vad_probs or []),
        streaming_stt=FakeStreamingSTT(worker, words=("next", "question")),
        final_stt=FakeFinalSTT(worker, transcripts=("next question",)),
        llm=llm,
        tts=FakeTTS(worker, chunks_per_word=1),
        watchdogs=WatchdogConfig(playback_ack_timeout_s=0.05),
        context_token_cap=context_token_cap,
        on_context_summary=on_context_summary,
        summary_timeout_s=summary_timeout_s,
    )


def test_resume_creates_persists_and_reuses_summary_without_second_llm_call(tmp_path, monkeypatch):
    monkeypatch.setattr(ws_resume, "LIVE_CONTEXT_TOKEN_CAP", 1500)
    turns = _long_turns(20)
    store = SessionStore(tmp_path)
    store.save_session(paused_record(SGOOD, turns=turns, duration_ms=30_000))

    def bundle_fn(worker: GpuWorker):
        b = chat_bundle(worker)
        assert isinstance(b.llm, FakeLLM)
        b.llm.chat_answer = "The user targeted 20ms latency and chose sharded Postgres."
        return b

    with live_app(tmp_path, bundle_fn=bundle_fn) as (client, manager, bundle, _):
        assert isinstance(bundle.llm, FakeLLM)
        with hello_resume(client, SGOOD) as ws:
            ws.receive_json()
            receive_json_until(ws, is_restoring("ready"))
            assert len(bundle.llm.chat_calls) == 1
            call = bundle.llm.chat_calls[0]
            assert call["thinking"] is False
            assert call["max_thinking_tokens"] == 0
            assert call["max_tokens"] <= SUMMARY_MAX_TOKENS
            controller = manager.active_controller
            assert controller is not None
            summary = controller.context_summary
            assert summary is not None
            assert summary.text == "The user targeted 20ms latency and chose sharded Postgres."
            assert controller.history[0]["content"] == turns[summary.through_turn]["text"].strip()
            kv = "".join(bundle.llm.kv_state)
            assert f"{SUMMARY_PREFIX}{summary.text}" in kv
            assert turns[summary.through_turn]["text"].strip() in kv
            assert turns[0]["text"].strip() not in kv
            ws.send_json({"type": "session.pause", "ctrl_seq": 1})
            receive_until_state(ws, "paused")
        wait_released(manager, store, SGOOD)

        persisted = store.get_session(SGOOD)
        assert persisted is not None
        assert len(persisted["transcript"]) == 20
        saved_summary = persisted.get("context_summary")
        assert isinstance(saved_summary, dict)
        assert saved_summary["through_turn"] == summary.through_turn
        assert saved_summary["text"] == summary.text
        assert isinstance(saved_summary["model"], str) and saved_summary["model"]
        assert isinstance(saved_summary["updated_at"], str) and saved_summary["updated_at"]

        with hello_resume(client, SGOOD) as ws:
            ws.receive_json()
            receive_json_until(ws, is_restoring("ready"))
            assert len(bundle.llm.chat_calls) == 1
            controller = manager.active_controller
            assert controller is not None
            assert controller.context_summary is not None
            assert controller.context_summary.through_turn == saved_summary["through_turn"]
            assert (
                controller.history[0]["content"]
                == turns[saved_summary["through_turn"]]["text"].strip()
            )
            ws.send_json({"type": "session.end", "ctrl_seq": 2})
            receive_until_state(ws, "ended")

        final = store.get_session(SGOOD)
        assert final is not None and len(final["transcript"]) == 20


def test_resume_folds_previous_summary_when_new_turns_exceed_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(ws_resume, "LIVE_CONTEXT_TOKEN_CAP", 1500)
    turns = _long_turns(24)
    rec = paused_record(SGOOD, turns=turns, duration_ms=40_000)
    rec["context_summary"] = {
        "through_turn": 4,
        "text": "Earlier summary of turns 1 to 4.",
        "model": "test-model",
        "updated_at": "2026-12-12T00:00:00Z",
    }
    store = SessionStore(tmp_path)
    store.save_session(rec)

    def bundle_fn(worker: GpuWorker):
        b = chat_bundle(worker)
        assert isinstance(b.llm, FakeLLM)
        b.llm.chat_answer = "Updated rolling summary covering earlier and newer turns."
        return b

    with live_app(tmp_path, bundle_fn=bundle_fn) as (client, manager, bundle, _):
        assert isinstance(bundle.llm, FakeLLM)
        with hello_resume(client, SGOOD) as ws:
            ws.receive_json()
            receive_json_until(ws, is_restoring("ready"))
            assert len(bundle.llm.chat_calls) == 1
            user_prompt = bundle.llm.chat_calls[0]["messages"][-1]["content"]
            assert "Earlier summary of turns 1 to 4." in user_prompt
            assert "Turn number 5 " in user_prompt
            assert "Turn number 1 " not in user_prompt
            controller = manager.active_controller
            assert controller is not None and controller.context_summary is not None
            assert controller.context_summary.through_turn > 4
            assert (
                controller.history[0]["content"]
                == turns[controller.context_summary.through_turn]["text"].strip()
            )
            ws.send_json({"type": "session.end", "ctrl_seq": 1})
            receive_until_state(ws, "ended")


def test_resume_summary_failure_falls_back_to_trim_note_and_keeps_transcript(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(ws_resume, "LIVE_CONTEXT_TOKEN_CAP", 1500)
    turns = _long_turns(20)
    store = SessionStore(tmp_path)
    store.save_session(paused_record(SGOOD, turns=turns, duration_ms=30_000))

    def bundle_fn(worker: GpuWorker):
        b = chat_bundle(worker)
        assert isinstance(b.llm, FakeLLM)
        b.llm.chat_answer = ""
        return b

    with (
        caplog.at_level(logging.WARNING, logger="voice_agent.session.summary"),
        live_app(tmp_path, bundle_fn=bundle_fn) as (client, manager, bundle, _),
    ):
        assert isinstance(bundle.llm, FakeLLM)
        with hello_resume(client, SGOOD) as ws:
            ws.receive_json()
            receive_json_until(ws, is_restoring("ready"))
            kv = "".join(bundle.llm.kv_state)
            assert TRIMMED_NOTE in kv
            assert SUMMARY_PREFIX not in kv
            controller = manager.active_controller
            assert controller is not None
            assert controller.context_summary is None
            assert len(controller.utterances) == 20 and len(controller.history) < 20
            ws.send_json({"type": "session.end", "ctrl_seq": 1})
            receive_until_state(ws, "ended")
        final = store.get_session(SGOOD)
        assert final is not None
        assert len(final["transcript"]) == 20
        assert "context_summary" not in final
        assert len(caplog.records) == 1


async def test_live_session_triggers_summary_at_idle_and_applies_at_turn_boundary():
    persisted: list[ContextSummary] = []

    async def on_summary(summary: ContextSummary) -> None:
        persisted.append(summary)

    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=("Reply one with details. " * 25, "Reply two. " * 25, "Final reply."),
            chat_answer="Compact live summary of earlier turns.",
        )
        ctrl = _make_controller(
            worker,
            llm=llm,
            context_token_cap=1150,
            on_context_summary=on_summary,
        )
        await ctrl.start()
        await ctrl.run_assistant_turn("User message one with numbers 100k QPS. " * 20)
        await ctrl.wait_for_background()
        assert len(llm.chat_calls) == 0
        await ctrl.run_assistant_turn("User message two with Postgres constraint. " * 20)
        await ctrl.wait_for_background()

        assert len(llm.chat_calls) == 1
        assert ctrl.context_summary is None
        assert len(persisted) == 0

        await ctrl.run_assistant_turn("What should we scale next?")
        assert ctrl.context_summary is not None
        assert ctrl.context_summary.text == "Compact live summary of earlier turns."
        assert len(persisted) == 1
        assert persisted[0] == ctrl.context_summary
        last_prompt = llm.calls[-1]
        assert (
            f"{SUMMARY_PREFIX}Compact live summary of earlier turns." in last_prompt[0]["content"]
        )
        first_verbatim = ctrl.utterances[ctrl.context_summary.through_turn].text
        assert last_prompt[1]["content"] == first_verbatim
        assert len(ctrl.utterances) == 6
        await ctrl.end()


async def test_live_session_summary_cancelled_by_new_speech():
    with GpuWorker() as worker:
        llm = FakeLLM(
            worker,
            responses=("Reply one. " * 25, "Reply two. " * 25, "Reply three."),
            first_token_delay_s=0.0,
            chat_answer="Slow summary that should be cancelled.",
        )
        vad_probs = [0.9] * 5 + [0.1] * 25
        ctrl = _make_controller(worker, llm=llm, vad_probs=vad_probs, context_token_cap=650)
        await ctrl.start()
        await ctrl.run_assistant_turn("User turn one. " * 20)
        llm.first_token_delay_s = 0.0
        await ctrl.run_assistant_turn("User turn two. " * 20)
        llm.first_token_delay_s = 0.25
        await ctrl.wait_for_background()
        ctrl._summary._pending_summary = None

        llm.chat_calls.clear()
        llm.first_token_delay_s = 0.25
        ctrl._maybe_schedule_summary()
        assert ctrl._summary.has_pending
        await asyncio.sleep(0.02)

        for _ in range(5):
            await ctrl.handle_audio_up(b"\x10\x00" * 512)
        await ctrl.wait_for_background()
        assert ctrl._summary._pending_summary is None
        assert ctrl.context_summary is None
        await ctrl.end()


async def test_live_session_summary_failure_falls_back_logs_once_and_retries_later(caplog):
    with (
        caplog.at_level(logging.WARNING, logger="voice_agent.session.summary"),
        GpuWorker() as worker,
    ):
        llm = FakeLLM(
            worker,
            responses=("Reply one. " * 25, "Reply two. " * 25, "Reply three. " * 25, "Reply four."),
            chat_answer="",
        )
        ctrl = _make_controller(worker, llm=llm, context_token_cap=950)
        await ctrl.start()
        await ctrl.run_assistant_turn("User turn one. " * 20)
        await ctrl.wait_for_background()
        assert len(llm.chat_calls) == 0
        await ctrl.run_assistant_turn("User turn two. " * 20)
        await ctrl.wait_for_background()
        assert len(llm.chat_calls) == 1
        assert len(caplog.records) == 1

        await ctrl.run_assistant_turn("User turn three. " * 20)
        assert TRIMMED_NOTE in llm.calls[-1][0]["content"]
        assert ctrl.context_summary is None
        await ctrl.wait_for_background()
        assert len(llm.chat_calls) == 2
        assert len(caplog.records) == 1

        llm.chat_answer = "Recovered rolling summary."
        await ctrl.run_assistant_turn("User turn four. " * 20)
        await ctrl.wait_for_background()
        await ctrl.run_assistant_turn("User turn five.")
        assert ctrl.context_summary is not None
        assert ctrl.context_summary.text == "Recovered rolling summary."
        assert f"{SUMMARY_PREFIX}Recovered rolling summary." in llm.calls[-1][0]["content"]
        await ctrl.end()


async def test_summarize_turns_handles_timeout_and_error(caplog):
    with (
        caplog.at_level(logging.WARNING, logger="voice_agent.session.summary"),
        GpuWorker() as worker,
    ):
        slow_llm = FakeLLM(worker, first_token_delay_s=0.3, chat_answer="Never finishes")
        res = await summarize_turns(
            slow_llm,
            [{"speaker": "user", "text": "We need 50k RPS."}],
            through_turn=1,
            timeout_s=0.05,
        )
        assert res is None

        err_llm = FakeLLM(worker, fail_with=RuntimeError("boom"))
        res2 = await summarize_turns(
            err_llm,
            [{"speaker": "user", "text": "We need 50k RPS."}],
            through_turn=1,
        )
        assert res2 is None
        assert len(caplog.records) == 2


def test_build_summary_messages_persona_neutral_and_third_person():
    msgs = build_summary_messages(
        [{"speaker": "user", "text": "Budget is 10ms p99 on diagram."}],
        previous_summary="User chose Go.",
    )
    assert msgs[0]["role"] == "system"
    assert "third person" in msgs[0]["content"].lower()
    assert "Previous summary:" in msgs[1]["content"]
    assert "User chose Go." in msgs[1]["content"]
    assert "User: Budget is 10ms p99 on diagram." in msgs[1]["content"]


def test_storage_backward_compatible_without_context_summary(tmp_path):
    store = SessionStore(tmp_path)
    rec = paused_record(SGOOD, turns=_long_turns(4))
    store.save_session(rec)
    loaded = store.get_session(SGOOD)
    assert loaded is not None
    assert "context_summary" not in loaded

    rec["context_summary"] = {"through_turn": 0, "text": "bad", "model": "m", "updated_at": "t"}
    store.save_session(rec)
    loaded_bad = store.get_session(SGOOD)
    assert loaded_bad is not None
    assert "context_summary" not in loaded_bad


def test_scorecard_written_eval_and_chat_prompts_unaffected_by_context_summary():
    base_session: dict[str, Any] = {
        "id": SGOOD,
        "mode": "system_design",
        "topic": "Design a URL shortener",
        "notes": "100k RPS, 10 year retention",
        "transcript": [
            {"speaker": "agent", "text": "Let's design a URL shortener.", "at_ms": 0},
            {"speaker": "user", "text": "We need 100k reads per second.", "at_ms": 5000},
        ],
        "metrics": {"total_words": 100, "duration_ms": 60000, "wpm": 100},
    }
    with_summary = {
        **base_session,
        "context_summary": {
            "through_turn": 1,
            "text": "Summary should not affect offline prompts.",
            "model": "test-model",
            "updated_at": "2026-12-12T00:00:00Z",
        },
    }
    assert build_scorecard_prompt(base_session) == build_scorecard_prompt(with_summary)
    assert build_written_eval_prompt(base_session) == build_written_eval_prompt(with_summary)
    assert build_chat_prompt(base_session, [], "How did I do?") == build_chat_prompt(
        with_summary, [], "How did I do?"
    )

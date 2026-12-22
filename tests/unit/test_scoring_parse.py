import asyncio
import json

import pytest

from voice_agent.gpu_worker import GpuWorker
from voice_agent.models.fakes import FakeLLM
from voice_agent.scoring.parse import (
    ScoreValidationError,
    extract_json_object,
    parse_and_validate_scorecard,
    parse_and_validate_written_eval,
)
from voice_agent.scoring.prompt import (
    build_scorecard_prompt,
    build_written_eval_prompt,
)
from voice_agent.scoring.runner import run_scorecard_job, run_written_eval_job


def _sample_scorecard_dict() -> dict:
    return {
        "axes": [
            {
                "id": "requirements",
                "covered": True,
                "score": 4,
                "summary": "Clear requirements.",
                "evidence": [{"turn": 1, "quote": "stateless API servers"}],
                "gap": "Add p99 latency target.",
            },
            {
                "id": "capacity",
                "covered": False,
                "score": None,
                "summary": "Not discussed.",
                "evidence": [],
                "gap": "Estimate peak QPS.",
            },
            {
                "id": "api_data",
                "covered": True,
                "score": 3,
                "summary": "Outlined endpoints.",
                "evidence": [{"turn": 1, "quote": "Redis cache"}],
                "gap": "Define idempotency.",
            },
            {
                "id": "scaling",
                "covered": True,
                "score": 5,
                "summary": "Good partitioning.",
                "evidence": [{"turn": 2, "quote": "shard by tenant id"}],
                "gap": "Detail hot-key failover.",
            },
            {
                "id": "tradeoffs",
                "covered": True,
                "score": 4,
                "summary": "Solid tradeoffs.",
                "evidence": [{"turn": 1, "quote": "not actually in transcript"}],
                "gap": "Discuss consistency windows.",
            },
            {
                "id": "communication",
                "covered": True,
                "score": 4,
                "summary": "Structured answer.",
                "evidence": [{"turn": 1, "quote": "PostgreSQL"}],
                "gap": "State assumptions aloud.",
            },
        ],
        "overall": {"bar": "meets", "summary": "Solid interview."},
        "drills": [
            {
                "axis": "capacity",
                "title": "QPS drill",
                "task": "Compute QPS from DAU.",
                "minutes": 10,
                "success": "Within 2x.",
            },
            {
                "axis": "api_data",
                "title": "API drill",
                "task": "Write idempotent POST contract.",
                "minutes": 15,
                "success": "Covers retries.",
            },
            {
                "axis": "tradeoffs",
                "title": "Cache drill",
                "task": "Compare write-through vs write-back.",
                "minutes": 12,
                "success": "Names failure mode.",
            },
        ],
    }


def test_extract_json_handles_fenced_and_prose() -> None:
    fenced = 'Here is your score:\n```json\n{"a": 1}\n```\nDone.'
    assert extract_json_object(fenced) == {"a": 1}
    prose = 'Sure! {"b": "hello {world}"} hope that helps.'
    assert extract_json_object(prose) == {"b": "hello {world}"}
    with pytest.raises(ScoreValidationError):
        extract_json_object("no json here")


def test_parse_scorecard_verifies_quotes_drops_hallucinated_and_computes_mean() -> None:
    transcript = [
        {
            "speaker": "user",
            "text": (
                "I would start with stateless API servers and a Redis cache in front of PostgreSQL."
            ),
        },
        {"speaker": "user", "text": "We can shard by tenant id for write scaling."},
    ]
    raw = json.dumps(_sample_scorecard_dict())
    parsed = parse_and_validate_scorecard(raw, transcript=transcript, notes="API: POST /v1/check")
    assert parsed["overall_score"] == 4.0
    by_id = {a["id"]: a for a in parsed["axes"]}
    assert by_id["capacity"]["covered"] is False
    assert by_id["capacity"]["score"] is None
    assert by_id["tradeoffs"]["evidence"] == []
    assert by_id["tradeoffs"].get("evidence_unverified") is True
    assert len(by_id["requirements"]["evidence"]) == 1
    assert len(parsed["drills"]) == 3


def test_parse_scorecard_rejects_bad_axes_scores_and_drills() -> None:
    transcript = [{"speaker": "user", "text": "stateless API servers Redis cache PostgreSQL"}]

    missing_axis = _sample_scorecard_dict()
    missing_axis["axes"].pop()
    with pytest.raises(ScoreValidationError):
        parse_and_validate_scorecard(json.dumps(missing_axis), transcript=transcript)

    bad_score = _sample_scorecard_dict()
    bad_score["axes"][0]["score"] = 6
    with pytest.raises(ScoreValidationError):
        parse_and_validate_scorecard(json.dumps(bad_score), transcript=transcript)

    uncovered_with_score = _sample_scorecard_dict()
    uncovered_with_score["axes"][1]["score"] = 2
    with pytest.raises(ScoreValidationError):
        parse_and_validate_scorecard(json.dumps(uncovered_with_score), transcript=transcript)

    bad_drills = _sample_scorecard_dict()
    bad_drills["drills"][0]["minutes"] = 90
    with pytest.raises(ScoreValidationError):
        parse_and_validate_scorecard(json.dumps(bad_drills), transcript=transcript)


def test_prompts_include_transcript_notes_diagram_and_metrics() -> None:
    sd_session = {
        "mode": "system_design",
        "topic": "Design a rate limiter",
        "active_duration_ms": 600_000,
        "transcript": [{"speaker": "user", "text": "Token bucket per tenant.", "at_ms": 1000}],
        "notes": "Non-functional: 100k QPS",
        "diagram_analysis": {"status": "done", "text": "Diagram shows Gateway -> Redis -> DB."},
    }
    sd_msgs = build_scorecard_prompt(sd_session)
    assert "strict but fair Staff Engineer" in sd_msgs[0]["content"]
    assert "Non-functional: 100k QPS" in sd_msgs[1]["content"]
    assert "Diagram shows Gateway -> Redis -> DB." in sd_msgs[1]["content"]
    assert "Token bucket per tenant." in sd_msgs[1]["content"]

    tm_session = {
        "mode": "toastmasters",
        "topic": "Night buses",
        "active_duration_ms": 90_000,
        "metrics": {"words_per_minute": 142.0, "filler_total": 3},
        "transcript": [
            {"speaker": "user", "text": "Night buses keep cities moving.", "at_ms": 1000},
            {"speaker": "agent", "text": "Great opening and steady pace.", "at_ms": 91000},
        ],
    }
    tm_msgs = build_written_eval_prompt(tm_session)
    assert "142 words per minute" in tm_msgs[1]["content"]
    assert "Filler words: 3" in tm_msgs[1]["content"]
    assert "Night buses keep cities moving." in tm_msgs[1]["content"]
    assert "Great opening and steady pace." in tm_msgs[1]["content"]


def test_parse_written_eval_verifies_quotes_and_strips_unverified() -> None:
    transcript = [{"speaker": "user", "text": "Night buses keep cities moving every single night."}]
    payload = {
        "commend_1": 'Your phrase "keep cities moving" landed cleanly.',
        "recommend": 'Avoid saying "invented phrase not spoken" when transitioning.',
        "commend_2": "Strong finish with calm pacing.",
        "summary": "Clear speech with 142 WPM.",
        "focus_next": "Pause silently instead of fillers.",
    }
    parsed = parse_and_validate_written_eval(json.dumps(payload), transcript=transcript)
    assert '"keep cities moving"' in parsed["commend_1"]
    assert '"invented phrase not spoken"' not in parsed["recommend"]
    assert "invented phrase not spoken" in parsed["recommend"]


async def test_scorecard_and_written_eval_one_repair_retry_then_fail() -> None:
    long_text = " ".join(["stateless API servers Redis cache PostgreSQL shard by tenant id"] * 6)
    session = {
        "mode": "system_design",
        "topic": "Rate limiter",
        "active_duration_ms": 120_000,
        "transcript": [{"speaker": "user", "text": long_text, "at_ms": 1000}],
        "notes": "",
        "diagram_analysis": {"status": "none"},
    }
    valid_json = json.dumps(_sample_scorecard_dict())

    with GpuWorker() as worker:
        seq1 = iter(["not json", valid_json])
        llm_repair = FakeLLM(worker, chat_answer=lambda _msgs: next(seq1))
        res = await run_scorecard_job(llm_repair, session, cancel_event=asyncio.Event())
        assert res["status"] == "done"
        assert len(llm_repair.chat_calls) == 2

        seq2 = iter(["bad 1", "bad 2"])
        llm_fail = FakeLLM(worker, chat_answer=lambda _msgs: next(seq2))
        with pytest.raises(ScoreValidationError):
            await run_scorecard_job(llm_fail, session, cancel_event=asyncio.Event())
        assert len(llm_fail.chat_calls) == 2

        tm_session = {
            "mode": "toastmasters",
            "topic": "Buses",
            "active_duration_ms": 60_000,
            "transcript": [{"speaker": "user", "text": "Hello world from stage.", "at_ms": 1000}],
            "metrics": {"words_per_minute": 100.0},
        }
        good_written = json.dumps(
            {
                "commend_1": 'Good opening with "Hello world".',
                "recommend": "Slow down slightly.",
                "commend_2": "Clear ending.",
                "summary": "Good talk.",
                "focus_next": "Pause more.",
            }
        )
        seq3 = iter(["{}", good_written])
        llm_tm = FakeLLM(worker, chat_answer=lambda _msgs: next(seq3))
        tm_res = await run_written_eval_job(llm_tm, tm_session, cancel_event=asyncio.Event())
        assert tm_res["status"] == "done"
        assert len(llm_tm.chat_calls) == 2


def test_scorecard_evidence_turn_is_resolved_to_matching_transcript_line() -> None:
    transcript = [
        {"speaker": "agent", "text": "Please design a link shortener."},
        {"speaker": "user", "text": "Let us clarify functional requirements first."},
        {"speaker": "agent", "text": "Sure, focus on read-heavy traffic."},
        {"speaker": "user", "text": "We will use stateless API servers with a Redis cache."},
        {"speaker": "agent", "text": "How do you scale storage?"},
        {"speaker": "user", "text": "We can shard PostgreSQL by tenant id."},
    ]
    payload = _sample_scorecard_dict()
    payload["axes"][0]["evidence"] = [
        {"turn": 1, "quote": "stateless API servers with a Redis cache"}
    ]
    payload["axes"][3]["evidence"] = [{"turn": 2, "quote": "shard PostgreSQL by tenant id"}]
    parsed = parse_and_validate_scorecard(json.dumps(payload), transcript=transcript)
    by_id = {axis["id"]: axis for axis in parsed["axes"]}
    assert by_id["requirements"]["evidence"] == [
        {"turn": 4, "quote": "stateless API servers with a Redis cache"}
    ]
    assert by_id["scaling"]["evidence"] == [{"turn": 6, "quote": "shard PostgreSQL by tenant id"}]


def test_scorecard_evidence_never_quotes_the_interviewer() -> None:
    transcript = [
        {"speaker": "user", "text": "We need a clear picture of the read-heavy workload."},
        {"speaker": "agent", "text": "That gives us a clear picture of the scale."},
        {"speaker": "agent", "text": "So you need a clear picture first."},
    ]
    payload = _sample_scorecard_dict()
    for axis in payload["axes"]:
        axis["evidence"] = []
    payload["axes"][0]["evidence"] = [
        {"turn": 2, "quote": "That gives us a clear picture of the scale"}
    ]
    payload["axes"][1]["evidence"] = [{"turn": 3, "quote": "need a clear picture"}]
    parsed = parse_and_validate_scorecard(json.dumps(payload), transcript=transcript)
    first, second = parsed["axes"][:2]
    assert first["evidence"] == []
    assert first["evidence_unverified"] is True
    assert second["evidence"] == [{"turn": 1, "quote": "need a clear picture"}]

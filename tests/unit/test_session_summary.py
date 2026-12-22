from typing import Any

from voice_agent.storage.record import normalize_session_record, summary_from_record

SESSION_ID = "20261222T090000Z-abc123"


def _summary(**extra: Any) -> dict[str, Any]:
    raw = {
        "id": SESSION_ID,
        "mode": "system_design",
        "started_at": "2026-12-22T09:00:00Z",
        "status": "ended",
    }
    record = normalize_session_record(SESSION_ID, {**raw, **extra})
    assert record is not None
    return summary_from_record(record)


def test_summary_carries_scores_of_a_finished_scorecard():
    axes = [
        {"id": "requirements", "covered": True, "score": 4},
        {"id": "capacity", "covered": False, "score": 2},
    ]
    summary = _summary(scorecard={"status": "done", "overall_score": 3.6, "axes": axes})
    assert summary["scores"] == {"overall": 3.6, "axes": {"requirements": 4, "capacity": None}}


def test_summary_has_no_scores_until_scoring_is_done():
    assert "scores" not in _summary()
    assert "scores" not in _summary(scorecard={"status": "running", "overall_score": 3})


def test_summary_ignores_malformed_scores():
    card = {"status": "done", "overall_score": "high", "axes": ["x", {"id": 3}, {"id": "scaling"}]}
    assert _summary(scorecard=card)["scores"] == {"overall": None, "axes": {"scaling": None}}


def test_summary_carries_speech_pace():
    assert _summary(metrics={"words_per_minute": 131.5})["words_per_minute"] == 131.5
    assert "words_per_minute" not in _summary(metrics={"words_per_minute": True})

import pytest

from voice_agent.chat.prompt import build_chat_prompt
from voice_agent.metrics.format import (
    METRICS_PLAIN_LANGUAGE_RULE,
    format_delivery_metrics_for_prompt,
    is_large_lead_in,
)
from voice_agent.scoring.prompt import build_written_eval_prompt
from voice_agent.session.turn_context import build_spoken_evaluation_instruction

RAW_METRIC_KEYS = (
    "duration_s",
    "target_window",
    "within_window",
    "total_words",
    "words_per_minute",
    "filler_counts",
    "filler_total",
    "filler_per_minute",
    "long_pauses",
    "pauses_measured",
    "pause_positions_ms",
    "lead_in_s",
    "trailing_s",
)


def _sample_metrics(*, lead_in_s: float = 28.1, duration_s: float = 82.3) -> dict[str, object]:
    return {
        "duration_s": duration_s,
        "target_window": {"min_s": 60, "max_s": 120},
        "within_window": "within",
        "total_words": 120,
        "words_per_minute": 87.5,
        "filler_counts": {"um": 1},
        "filler_total": 1,
        "filler_per_minute": 0.7,
        "long_pauses": 1,
        "pauses_measured": True,
        "pause_positions_ms": [53984],
        "lead_in_s": lead_in_s,
        "trailing_s": 5.6,
    }


def _assert_no_raw_metric_keys(text: str) -> None:
    for key in RAW_METRIC_KEYS:
        assert key not in text, f"raw metric key leaked: {key}"


@pytest.mark.unit
def test_format_delivery_metrics_plain_labels_and_units() -> None:
    text = format_delivery_metrics_for_prompt(_sample_metrics())
    assert "Speaking time: 1:22 (within target 1:00 to 2:00)" in text
    assert "Words: 120" in text
    assert "Pace: 87.5 words per minute over the whole speech, silence included" in text
    assert "Filler words: 1 (0.7 per minute; um (1))" in text
    assert "Long pauses (2 s or more): 1, at 0:54" in text
    assert "Silence before starting: 28.1 s" in text
    assert "Silence after finishing: 5.6 s" in text
    assert "Pacing note:" in text
    assert (
        "state in that same sentence that it includes 28.1 seconds of silence before starting"
        in text
    )
    assert "{" not in text and "}" not in text
    _assert_no_raw_metric_keys(text)


@pytest.mark.unit
def test_format_delivery_metrics_handles_empty_and_unmeasured_pauses() -> None:
    assert format_delivery_metrics_for_prompt(None) == "No delivery metrics recorded."
    assert format_delivery_metrics_for_prompt({}) == "No delivery metrics recorded."
    text = format_delivery_metrics_for_prompt(
        {
            "duration_s": 60.0,
            "total_words": 90,
            "words_per_minute": 90.0,
            "filler_total": 0,
            "filler_per_minute": 0.0,
            "long_pauses": None,
            "pauses_measured": False,
            "lead_in_s": 2.0,
            "trailing_s": 1.0,
        }
    )
    assert "Long pauses (2 s or more): not measured" in text
    assert "Pacing note:" not in text
    _assert_no_raw_metric_keys(text)


@pytest.mark.unit
def test_is_large_lead_in_thresholds() -> None:
    assert is_large_lead_in({"lead_in_s": 10.1, "duration_s": 200.0}) is True
    assert is_large_lead_in({"lead_in_s": 10.0, "duration_s": 200.0}) is False
    assert is_large_lead_in({"lead_in_s": 8.0, "duration_s": 30.0}) is True
    assert is_large_lead_in({"lead_in_s": 7.0, "duration_s": 30.0}) is False
    assert is_large_lead_in({"lead_in_s": None, "duration_s": 60.0}) is False


@pytest.mark.unit
def test_written_eval_prompt_has_no_raw_metric_keys_or_json_metrics() -> None:
    session = {
        "mode": "toastmasters",
        "topic": "Short speech",
        "active_duration_ms": 82300,
        "metrics": _sample_metrics(),
        "transcript": [
            {"speaker": "user", "at_ms": 28100, "text": "Hello everyone today."},
            {"speaker": "agent", "at_ms": 83000, "text": "Great opening."},
        ],
    }
    messages = build_written_eval_prompt(session)
    sys_msg = messages[0]["content"]
    user_msg = messages[1]["content"]
    assert METRICS_PLAIN_LANGUAGE_RULE in sys_msg
    assert "## Delivery metrics\n" in user_msg
    assert "Delivery metrics JSON" not in user_msg
    assert "{" not in user_msg and "}" not in user_msg
    assert "Pacing note:" in user_msg
    _assert_no_raw_metric_keys(user_msg)


@pytest.mark.unit
def test_spoken_eval_instruction_has_no_raw_metric_keys_and_includes_pacing_note() -> None:
    large = build_spoken_evaluation_instruction(_sample_metrics(lead_in_s=28.1, duration_s=82.3))
    assert "{" not in large and "}" not in large
    assert METRICS_PLAIN_LANGUAGE_RULE in large
    assert "Pacing note:" in large
    assert (
        "state in that same sentence that it includes 28.1 seconds of silence before starting"
        in large
    )
    assert "or do not praise pace" in large
    _assert_no_raw_metric_keys(large)

    small = build_spoken_evaluation_instruction(_sample_metrics(lead_in_s=2.0, duration_s=82.3))
    assert "Pacing note:" not in small
    assert METRICS_PLAIN_LANGUAGE_RULE in small
    _assert_no_raw_metric_keys(small)


@pytest.mark.unit
def test_chat_prompt_formats_metrics_without_raw_keys() -> None:
    session = {
        "mode": "toastmasters",
        "title": "Table Topics",
        "started_at": "2026-12-12T00:00:00Z",
        "active_duration_ms": 82300,
        "metrics": _sample_metrics(),
        "transcript": [{"speaker": "user", "at_ms": 28100, "text": "Hello everyone."}],
    }
    res = build_chat_prompt(session, [], "How was my pace?")
    sys_msg = res.messages[0]["content"]
    ctx_msg = res.messages[1]["content"]
    assert METRICS_PLAIN_LANGUAGE_RULE in sys_msg
    assert "## Delivery metrics" in ctx_msg
    assert "{" not in ctx_msg and "}" not in ctx_msg
    assert "Pacing note:" in ctx_msg
    _assert_no_raw_metric_keys(ctx_msg)


@pytest.mark.unit
def test_evaluation_prompts_enforce_positive_counts_and_number_formatting() -> None:
    session = {
        "mode": "toastmasters",
        "topic": "Short speech",
        "active_duration_ms": 82300,
        "metrics": _sample_metrics(lead_in_s=28.1, duration_s=82.3),
        "transcript": [
            {"speaker": "user", "at_ms": 28100, "text": "Hello everyone today."},
            {"speaker": "agent", "at_ms": 83000, "text": "Great opening."},
        ],
    }
    written_sys = build_written_eval_prompt(session)[0]["content"]
    written_user = build_written_eval_prompt(session)[1]["content"]
    spoken = build_spoken_evaluation_instruction(_sample_metrics(lead_in_s=28.1, duration_s=82.3))

    for prompt in (written_sys, spoken):
        assert "double negatives" in prompt
        assert "no filler words" in prompt
        assert "only 1 filler word" in prompt
        assert "same sentence" in prompt

    assert "28.1 seconds of silence before starting" in written_user
    assert "28.1 seconds of silence before starting" in spoken

    assert "digits with units" in written_sys
    assert "28 seconds, 88 words per minute" in written_sys
    assert "do not spell numbers out as words" in written_sys
    assert "Spell numbers and units out" not in written_sys

    assert "Spell numbers and units out in words for speech" in spoken
    assert "twenty-eight seconds, eighty-eight words per minute" in spoken
    assert "digits with units" not in spoken

import pytest

from voice_agent.metrics.delivery import (
    classify_window,
    compute_delivery_metrics,
    count_fillers,
    count_long_pauses,
    count_words,
    resolve_target_window,
)
from voice_agent.models.protocols import WordTiming
from voice_agent.session.conversation import Utterance


@pytest.mark.unit
def test_resolve_target_window_uses_explicit_preset_or_default() -> None:
    assert resolve_target_window({"target_min_s": 90, "target_max_s": 180}) == {
        "min_s": 90,
        "max_s": 180,
    }
    assert resolve_target_window({"preset": "tm_topics"}) == {"min_s": 60, "max_s": 120}
    assert resolve_target_window({"preset": "tm_standard"}) == {"min_s": 300, "max_s": 420}
    assert resolve_target_window({}, {"target_min_s": 120, "target_max_s": 240}) == {
        "min_s": 120,
        "max_s": 240,
    }
    assert resolve_target_window(None, None) == {"min_s": 300, "max_s": 420}


@pytest.mark.unit
def test_classify_window_under_within_over() -> None:
    window = {"min_s": 60, "max_s": 120}
    assert classify_window(59.9, window) == "under"
    assert classify_window(60.0, window) == "within"
    assert classify_window(120.0, window) == "within"
    assert classify_window(120.1, window) == "over"


@pytest.mark.unit
def test_count_words_and_fillers_ignore_like_so_and_substrings() -> None:
    text = (
        "Um, I like umbrellas, so basically you know we kind of sort of literally "
        "built an erm ah uh er hmm system, I mean it worked."
    )
    assert count_words(text) == 26
    counts = count_fillers(text)
    assert counts == {
        "ah": 1,
        "basically": 1,
        "er": 1,
        "erm": 1,
        "hmm": 1,
        "i mean": 1,
        "kind of": 1,
        "literally": 1,
        "sort of": 1,
        "uh": 1,
        "um": 1,
        "you know": 1,
    }
    assert "like" not in counts
    assert "so" not in counts


@pytest.mark.unit
def test_count_long_pauses_measures_only_when_timings_present() -> None:
    assert count_long_pauses(None) == (None, False)
    assert count_long_pauses([]) == (None, False)
    timings = [
        WordTiming(w="hello", s_ms=0, e_ms=400),
        WordTiming(w="world", s_ms=2400, e_ms=2800),
        WordTiming(w="again", s_ms=4799, e_ms=5100),
        WordTiming(w="today", s_ms=7500, e_ms=7900),
    ]
    assert count_long_pauses(timings) == (2, True)


@pytest.mark.unit
def test_compute_delivery_metrics_filters_user_utterances_and_computes_rates() -> None:
    utterances = [
        Utterance(turn_id=0, speaker="user", status="final", text="Uh good evening everyone."),
        Utterance(turn_id=1, speaker="agent", status="final", text="Great speech um uh."),
        Utterance(
            turn_id=0,
            speaker="user",
            status="final",
            text="You know, we basically launched six new routes.",
        ),
    ]
    metrics = compute_delivery_metrics(
        utterances,
        90_000,
        mode_config={"preset": "tm_topics"},
    )
    assert metrics["duration_s"] == 90.0
    assert metrics["target_window"] == {"min_s": 60, "max_s": 120}
    assert metrics["within_window"] == "within"
    assert metrics["total_words"] == 12
    assert metrics["words_per_minute"] == 8.0
    assert metrics["filler_counts"] == {"basically": 1, "uh": 1, "you know": 1}
    assert metrics["filler_total"] == 3
    assert metrics["filler_per_minute"] == 2.0
    assert metrics["long_pauses"] is None
    assert metrics["pauses_measured"] is False


@pytest.mark.unit
def test_compute_delivery_metrics_zero_speech_and_zero_duration() -> None:
    metrics = compute_delivery_metrics([], 0, mode_config={"preset": "tm_standard"})
    assert metrics["duration_s"] == 0.0
    assert metrics["within_window"] == "under"
    assert metrics["total_words"] == 0
    assert metrics["words_per_minute"] == 0.0
    assert metrics["filler_counts"] == {}
    assert metrics["filler_total"] == 0
    assert metrics["filler_per_minute"] == 0.0
    assert metrics["long_pauses"] is None
    assert metrics["pauses_measured"] is False

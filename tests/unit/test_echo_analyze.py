import numpy as np
import pytest

from bench.echo_analyze import (
    FRAME_MS,
    RULES,
    Rule,
    analyze,
    count_runs,
    evaluate_rule,
    frames_needed,
    interval_mask,
    missing_inputs,
    recommend,
    replay,
    runs,
    speech_segments,
)

pytestmark = pytest.mark.unit

RULE = {r.name: r for r in RULES}


def probs_with(n, bursts, level=0.9):
    probs = np.zeros(n, dtype=np.float32)
    for start, length in bursts:
        probs[start : start + length] = level
    return probs


def frames_for(ms):
    return frames_needed(ms)


def test_frames_needed_rounds_up():
    assert frames_needed(100) == 4
    assert frames_needed(200) == 7
    assert frames_needed(32) == 1


def test_runs_finds_start_and_length_including_edges():
    mask = np.array([1, 1, 0, 1, 0, 0, 1, 1, 1], dtype=bool)
    assert runs(mask) == [(0, 2), (3, 1), (6, 3)]
    assert runs(np.zeros(4, dtype=bool)) == []


def test_count_runs_by_minimum_duration():
    mask = np.zeros(40, dtype=bool)
    mask[0:4] = True
    mask[10:17] = True
    mask[20:21] = True
    assert count_runs(mask, 100) == 2
    assert count_runs(mask, 200) == 1
    assert count_runs(mask, 32) == 3


def test_speech_segments_merge_short_gaps_only():
    probs = np.zeros(100)
    probs[0:10] = 0.9
    probs[15:20] = 0.9
    probs[50:60] = 0.9
    assert speech_segments(probs, merge_gap_ms=300) == [
        (0, 20 * FRAME_MS),
        (50 * FRAME_MS, 60 * FRAME_MS),
    ]


def test_interval_mask_marks_overlapping_frames():
    mask = interval_mask(10, [(40, 100)])
    assert list(np.flatnonzero(mask)) == [1, 2, 3]
    assert not interval_mask(5, [(1000, 2000)]).any()


def test_replay_fires_once_per_run_at_confirmation_frame():
    probs = probs_with(30, [(5, 10)])
    playing = np.ones(30, dtype=bool)
    ignored = np.zeros(30, dtype=bool)
    events = replay(probs, playing, ignored, RULE["none"])
    assert events == [5 + frames_for(100) - 1]


def test_replay_needs_longer_run_while_playing_for_rule_c():
    probs = probs_with(60, [(5, 5), (30, 10)])
    playing = np.ones(60, dtype=bool)
    ignored = np.zeros(60, dtype=bool)
    assert replay(probs, playing, ignored, RULE["none"]) == [8, 33]
    assert replay(probs, playing, ignored, RULE["C"]) == [36]


def test_idle_uses_short_confirmation_even_for_rule_c():
    probs = probs_with(30, [(5, 5)])
    playing = np.zeros(30, dtype=bool)
    assert replay(probs, playing, np.zeros(30, dtype=bool), RULE["C"]) == [8]


def test_rule_a_threshold_only_applies_while_playing():
    probs = probs_with(40, [(2, 8), (25, 8)], level=0.7)
    playing = np.zeros(40, dtype=bool)
    playing[20:] = True
    events = replay(probs, playing, np.zeros(40, dtype=bool), RULE["A@0.8"])
    assert events == [5]


def test_ignored_frames_break_runs():
    probs = probs_with(30, [(5, 6)])
    ignored = np.zeros(30, dtype=bool)
    ignored[8] = True
    playing = np.ones(30, dtype=bool)
    assert replay(probs, playing, ignored, RULE["none"]) == []


def test_run_continuing_into_playback_counts_with_playing_confirmation():
    probs = probs_with(40, [(10, 20)])
    playing = np.zeros(40, dtype=bool)
    playing[15:] = True
    assert replay(probs, playing, np.zeros(40, dtype=bool), RULE["C"]) == [13]


def test_evaluate_rule_counts_only_playback_events_and_blocked_fraction():
    n = 100
    probs = probs_with(n, [(5, 10), (40, 10), (70, 10)])
    playing = np.zeros(n, dtype=bool)
    playing[30:90] = True
    ignored = np.zeros(n, dtype=bool)
    ignored[30:60] = True
    plain = evaluate_rule(probs, playing, ignored, RULE["none"])
    assert plain["false_barge_ins"] == 2
    assert plain["blocked_fraction"] == 0.0
    blocked = evaluate_rule(probs, playing, ignored, RULE["B"])
    assert blocked["false_barge_ins"] == 1
    assert blocked["blocked_fraction"] == 0.5


def results(**counts):
    return [{"rule": r.name, "false_barge_ins": counts.get(r.name, 5)} for r in RULES]


def test_recommend_prefers_c_when_clean():
    assert recommend(results(C=0, B=0))["rule"] == "C"


def test_recommend_falls_back_in_preference_order():
    assert recommend(results(B=0, **{"A@0.8": 0}))["rule"] == "A@0.8"
    assert recommend(results(B=0))["rule"] == "B"


def test_recommend_none_when_nothing_clean():
    out = recommend(results())
    assert out["rule"] is None
    assert "Headphones" in out["reason"]


def test_analyze_end_to_end_with_synthetic_echo():
    n = 400
    play_probs = probs_with(100, [(0, 50)])
    rec = probs_with(n, [(120, 4), (150, 10), (330, 10)], level=0.6)
    out = analyze(rec, play_probs, offset_ms=100 * FRAME_MS, duration_ms=100 * FRAME_MS)
    by_rule = {r["rule"]: r for r in out["rules"]}
    assert out["covers_playback"]
    assert out["playing_frames"] == 100
    assert out["voiced_runs_during_playback"] == {"ge_200ms": 1, "ge_100ms": 2}
    assert out["voiced_runs_outside_playback"]["ge_200ms"] == 1
    assert by_rule["none"]["false_barge_ins"] == 2
    assert by_rule["C"]["false_barge_ins"] == 1
    assert by_rule["A@0.7"]["false_barge_ins"] == 0
    assert by_rule["B"]["false_barge_ins"] == 1
    assert out["recommendation"]["rule"] == "A@0.7"


def test_analyze_flags_short_recording():
    out = analyze(np.zeros(50), np.zeros(10), offset_ms=1000, duration_ms=5000)
    assert not out["covers_playback"]


def test_rule_dataclass_defaults_are_unguarded():
    rule = Rule("x")
    assert (rule.threshold_playing, rule.confirm_playing_ms, rule.ignore_playback) == (
        0.5,
        100,
        False,
    )


def test_missing_inputs_names_first_missing_file(tmp_path):
    present = tmp_path / "a"
    present.write_text("x")
    assert "recording" in str(missing_inputs(tmp_path / "nope", present, present))
    assert "meta" in str(missing_inputs(present, tmp_path / "nope", present))
    assert "playback" in str(missing_inputs(present, present, tmp_path / "nope"))
    assert missing_inputs(present, present, present) is None

import numpy as np
import pytest

from bench import meralion_bench as mb
from bench.meralion_worker import strip_speaker_tag

pytestmark = pytest.mark.unit


def test_normalize_words_strips_punctuation_and_case():
    text = "Hello, World! It's twenty-one (uh) 1,000 dollars."
    assert mb.normalize_words(text) == [
        "hello",
        "world",
        "its",
        "twenty",
        "one",
        "uh",
        "1000",
        "dollars",
    ]


def test_word_error_rate_counts_each_error_kind():
    sub = mb.word_error_rate("the cat sat".split(), "the cat sit".split())
    assert (sub["substitutions"], sub["deletions"], sub["insertions"]) == (1, 0, 0)
    dele = mb.word_error_rate("the cat sat".split(), "the sat".split())
    assert (dele["substitutions"], dele["deletions"], dele["insertions"]) == (0, 1, 0)
    ins = mb.word_error_rate("the cat".split(), "the big cat".split())
    assert (ins["substitutions"], ins["deletions"], ins["insertions"]) == (0, 0, 1)
    assert sub["wer"] == pytest.approx(1 / 3)


def test_word_error_rate_is_directional():
    assert mb.word_error_rate(["a"], ["a", "b", "c"])["wer"] == pytest.approx(2.0)
    assert mb.word_error_rate(["a", "b", "c"], ["a"])["wer"] == pytest.approx(2 / 3)


def test_top_spans_merges_adjacent_errors_and_counts_repeats():
    ref = "ok lah we go to the shop ok lah we go to the market".split()
    hyp = "okay la we go to the shop okay la we go to the market".split()
    spans = mb.top_spans(mb.align(ref, hyp))
    assert spans[0] == {"reference": "ok lah", "hypothesis": "okay la", "count": 2}
    assert len(spans) == 1


def test_digit_word_differences_finds_style_mismatches():
    ref = "in nineteen sixty five we had 3 cats".split()
    hyp = "in 1965 we had three cats".split()
    found = mb.digit_word_differences(mb.align(ref, hyp))
    assert found["total"] == 2


def test_number_style_stats_and_token_counts():
    words = "lah can you give me 2 or three lah".split()
    assert mb.number_style_stats(words) == {"digit_tokens": 1, "number_word_tokens": 1}
    assert mb.count_tokens(words, ("lah", "can", "sia")) == {"lah": 2, "can": 1, "sia": 0}


def test_longest_repeat_detects_ngram_loops():
    words = "so we go and so we go and so we go and so we go and home".split()
    found = mb.longest_repeat(words)
    assert found["repeats"] == 4
    assert found["ngram"] in ("so we go and", "we go and so", "go and so we", "and so we go")
    assert mb.longest_repeat("one two three four".split())["repeats"] == 1


def test_chunk_flags_marks_empty_loops_and_cap():
    empty = mb.chunk_flags("", 20.0, 12.0, 3, 512)
    assert empty["empty_for_voiced"] and not empty["repeat_loop"]
    silent = mb.chunk_flags("", 20.0, 0.2, 3, 512)
    assert not silent["empty_for_voiced"]
    loop = mb.chunk_flags("la " * 10, 5.0, 5.0, 512, 512)
    assert loop["repeat_loop"] and loop["hit_token_cap"]
    assert loop["words_per_s"] == pytest.approx(2.0)


def synthetic_probs(speech_runs, total_s):
    probs = np.zeros(int(total_s / mb.WINDOW_S), dtype=np.float32)
    for start, end in speech_runs:
        probs[int(start / mb.WINDOW_S) : int(end / mb.WINDOW_S)] = 0.9
    return probs


def speech_with_pauses(total_s, period_s):
    runs, start = [], 0.0
    while start < total_s:
        runs.append((start, min(start + period_s - 0.6, total_s)))
        start += period_s
    return runs


def check_plan(bounds, total_s):
    assert bounds[0][0] == 0.0
    assert bounds[-1][1] == pytest.approx(total_s)
    for (_, end), (start, _) in zip(bounds, bounds[1:], strict=False):
        assert end == pytest.approx(start)
    assert all(end - start <= mb.MAX_CHUNK_S + 1e-6 for start, end in bounds)


def test_plan_chunks_cuts_at_pauses_within_limit():
    total = 100.0
    probs = synthetic_probs(speech_with_pauses(total, 7.0), total)
    bounds, cuts = mb.plan_chunks(probs, total)
    check_plan(bounds, total)
    assert mb.HARD_CUT not in cuts
    assert len(bounds) == 4
    assert all(end - start >= mb.MIN_TAIL_S for start, end in bounds)


def test_plan_chunks_merges_short_tail_when_it_fits():
    total = 38.0
    probs = synthetic_probs(speech_with_pauses(total, 7.0), total)
    bounds, _ = mb.plan_chunks(probs, total)
    check_plan(bounds, total)
    assert all(end - start >= mb.MIN_TAIL_S for start, end in bounds)


def test_plan_chunks_resplits_when_merged_tail_would_exceed_limit():
    total = 62.0
    probs = synthetic_probs(speech_with_pauses(total, 7.0), total)
    bounds, _ = mb.plan_chunks(probs, total)
    check_plan(bounds, total)
    assert all(end - start >= mb.MIN_TAIL_S for start, end in bounds)


def test_plan_chunks_hard_cuts_continuous_speech():
    total = 75.0
    probs = synthetic_probs([(0.0, total)], total)
    bounds, cuts = mb.plan_chunks(probs, total)
    check_plan(bounds, total)
    assert cuts[mb.HARD_CUT] >= 2


def test_plan_chunks_short_audio_is_one_chunk():
    probs = synthetic_probs([(0.0, 6.0)], 6.0)
    assert mb.plan_chunks(probs, 6.0)[0] == [(0.0, 6.0)]


def test_voiced_seconds_counts_speech_windows():
    probs = synthetic_probs([(1.0, 3.0)], 10.0)
    assert mb.voiced_seconds(probs, 0.0, 10.0) == pytest.approx(2.0, abs=0.05)
    assert mb.voiced_seconds(probs, 5.0, 10.0) == 0.0


def test_swapout_page_limit_uses_page_size():
    assert mb.swapout_page_limit(16384) == 2**30 // 16384
    assert mb.swapout_page_limit(4096) == 4 * mb.swapout_page_limit(16384)


def test_real_time_factor():
    assert mb.real_time_factor(600.0, 150.0) == 4.0


def test_length_distribution_histogram():
    dist = mb.length_distribution([12.0, 14.0, 29.0, 30.0])
    assert dist["histogram_5s"] == {"10-15s": 2, "25-30s": 1, "30-35s": 1}
    assert dist["min"] == 12.0


def test_strip_speaker_tag():
    assert strip_speaker_tag("<Speaker1>: hello there") == "hello there"
    assert strip_speaker_tag("Speaker 1: hi") == "hi"
    assert strip_speaker_tag(" plain <Speaker1> text") == "plain <Speaker1> text"


def test_format_clock():
    assert mb.format_clock(75.5) == "01:15.50"


def test_agreement_can_ignore_fillers():
    with_fillers = mb.agreement("so uh we go um home", "so we go home")
    without = mb.agreement("so uh we go um home", "so we go home", skip_fillers=True)
    assert with_fillers["wer"] == pytest.approx(2 / 6)
    assert without["wer"] == 0.0

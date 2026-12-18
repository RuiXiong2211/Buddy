import pytest

from bench import vlm_bench as vb

pytestmark = pytest.mark.unit


def test_answer_passes_requires_every_group_and_ignores_commas():
    assert vb.answer_passes("It costs 3,275.60 SGD.", (("3275.60",), ("sgd",)))
    assert not vb.answer_passes("It costs 3,275.60.", (("3275.60",), ("sgd",)))


def test_answer_passes_matches_whole_tokens_only():
    assert vb.answer_passes("At 3 pm on Thursday.", (("thursday",), ("3",)))
    assert not vb.answer_passes("At 13 pm on Thursday.", (("thursday",), ("3",)))
    assert not vb.answer_passes("It is 2.5 inches.", (("5",),))


def test_fit_long_side_keeps_aspect_ratio():
    assert vb.fit_long_side((2048, 1152), 1024) == (1024, 576)
    assert vb.fit_long_side((1100, 700), 2200) == (2200, 1400)


def test_pick_cap_takes_largest_passing_row_within_budget():
    rows = [
        {"long_side": 512, "image_tokens": 144, "ttft_ms": 300.0, "passed": False},
        {"long_side": 1024, "image_tokens": 576, "ttft_ms": 900.0, "passed": True},
        {"long_side": 1568, "image_tokens": 1372, "ttft_ms": 1800.0, "passed": True},
        {"long_side": 2048, "image_tokens": 2304, "ttft_ms": 3200.0, "passed": True},
    ]
    assert vb.pick_cap(rows, 2000.0) == rows[2]
    assert vb.pick_cap(rows, 100.0) is None

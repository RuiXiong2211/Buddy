import pytest

from voice_agent.session.splitter import ClauseSplitter

pytestmark = pytest.mark.unit


def split_all(chunks: list[str]) -> list[str]:
    splitter = ClauseSplitter()
    out: list[str] = []
    for chunk in chunks:
        out.extend(splitter.push(chunk))
    out.extend(splitter.flush())
    return out


def test_splits_on_sentence_and_clause_terminators():
    text = "First sentence. Second! Third? Fourth; fifth: sixth."
    assert split_all([text]) == [
        "First sentence.",
        "Second!",
        "Third?",
        "Fourth;",
        "fifth:",
        "sixth.",
    ]


def test_does_not_split_on_abbreviations_or_initials():
    text = "Dr. Smith and Prof. J. R. Knuth compared e.g. Redis vs. Cassandra. Next point."
    assert split_all([text]) == [
        "Dr. Smith and Prof. J. R. Knuth compared e.g. Redis vs. Cassandra.",
        "Next point.",
    ]


def test_does_not_split_on_decimals_versions_ips_or_times():
    text = "Pi is 3.14 and server 127.0.0.1:8765 runs v1.2.3 at 12:30. Done."
    assert split_all([text]) == [
        "Pi is 3.14 and server 127.0.0.1:8765 runs v1.2.3 at 12:30.",
        "Done.",
    ]


def test_streaming_token_by_token_preserves_abbreviations_and_decimals():
    tokens = ["Dr", ".", " Lee", " measured", " 3", ".", "14", " ms", ".", " Great", "!"]
    assert split_all(tokens) == ["Dr. Lee measured 3.14 ms.", "Great!"]


def test_opening_clause_splits_on_comma_only_at_or_above_eight_words():
    short = "Sure, we can shard by user id. Next."
    assert split_all([short]) == ["Sure, we can shard by user id.", "Next."]

    long_opening = (
        "Since we expect heavy write throughput across regions, "
        "we should partition the log, and replicate asynchronously."
    )
    assert split_all([long_opening]) == [
        "Since we expect heavy write throughput across regions,",
        "we should partition the log, and replicate asynchronously.",
    ]


def test_does_not_split_mid_ellipsis():
    assert split_all(["Wait... let me check. Ready."]) == [
        "Wait... let me check.",
        "Ready.",
    ]


def test_empty_and_whitespace_flush_return_empty():
    splitter = ClauseSplitter()
    assert splitter.push("   ") == []
    assert splitter.flush() == []


def test_single_letter_period_suppressed_only_for_uppercase_initial_after_capitalised_word():
    assert split_all(["John F. Kennedy spoke. Next."]) == [
        "John F. Kennedy spoke.",
        "Next.",
    ]
    assert split_all(["Pick option A. What is the bottleneck?"]) == [
        "Pick option A.",
        "What is the bottleneck?",
    ]
    assert split_all(["In plan B. How do we scale?"]) == [
        "In plan B.",
        "How do we scale?",
    ]
    assert split_all(["Use value x. Next step."]) == [
        "Use value x.",
        "Next step.",
    ]
    assert split_all(["A. Next."]) == [
        "A.",
        "Next.",
    ]

import pytest

from voice_agent.models.filler import CANONICAL_FILLED_PAUSE, normalize_filled_pauses

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("variant", ["ah", "ahh", "ahhh", "uh", "uhh", "uhhh", "er", "err", "errr"])
def test_maps_standalone_ah_uh_er_and_elongated_variants_to_canonical_uh(variant):
    assert (
        normalize_filled_pauses(f"We use {variant} Redis here.")
        == f"We use {CANONICAL_FILLED_PAUSE} Redis here."
    )


def test_maps_hesitation_ah_and_uh_surrounded_by_commas_or_sentence_start():
    assert normalize_filled_pauses("We use, ah, Kafka and, er, Cassandra.") == (
        "We use, uh, Kafka and, uh, Cassandra."
    )
    assert normalize_filled_pauses("Ah, the API scales horizontally.") == (
        "uh, the API scales horizontally."
    )


def test_leaves_substrings_inside_real_words_untouched():
    text = "Go ahead to another water heater without any error or erratic bah."
    assert normalize_filled_pauses(text) == text


def test_leaves_hyphenated_expressions_like_uh_huh_and_uh_oh_untouched():
    text = "Uh-huh, uh-oh, and uh-uh stay unchanged."
    assert normalize_filled_pauses(text) == text


@pytest.mark.parametrize(
    "sentence",
    [
        "Ah, I see what you mean.",
        "Ah! That makes sense.",
        "Ah yes, we shard by tenant.",
        "Ah, okay, let us add a cache.",
        "Ah, got it.",
        "Open wide and say ah.",
    ],
)
def test_leaves_real_acknowledgment_and_exclamation_ah_untouched(sentence):
    assert normalize_filled_pauses(sentence) == sentence


def test_leaves_verb_to_err_and_uppercase_er_acronym_untouched():
    assert normalize_filled_pauses("To err is human, we may err on latency.") == (
        "To err is human, we may err on latency."
    )
    assert normalize_filled_pauses("The patient went to the ER.") == "The patient went to the ER."


def test_leaves_um_and_hmm_as_distinct_tokens():
    text = "Um, hmm, let me think."
    assert normalize_filled_pauses(text) == text

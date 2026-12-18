import json

import pytest

from bench.filler_score import (
    SCRIPT_PATH,
    Word,
    evaluate,
    group_tokens,
    main,
    non_contradiction,
    normalize,
    parse_reference,
    score,
    timing_violations,
    whisper_words,
)

pytestmark = pytest.mark.unit

REF_TEXT = """```script
So, let me start. {um} We build a shortener. {uh} Keys are short, {you know} and cached {um}
so reads are fast. {uh} Done.
```"""


def words(*items):
    return [Word(w, i * 400, i * 400 + 300) for i, w in enumerate(items)]


def ref():
    return parse_reference(REF_TEXT)


def hyp_from(ref_words, drop=()):
    kept = [r.w for i, r in enumerate(ref_words) if r.w not in drop]
    return words(*kept)


def test_normalize_strips_punctuation_and_case():
    assert normalize("Hello, World!") == "hello world"
    assert normalize("don't") == "don't"


def test_parse_reference_marks_fillers_and_groups():
    parsed = ref()
    kinds = [r.kind for r in parsed if r.kind]
    assert kinds == ["um", "uh", "you know", "you know", "um", "uh"]
    groups = {r.group for r in parsed if r.group is not None}
    assert groups == {0, 1, 2, 3, 4}
    assert parsed[0].w == "so" and parsed[0].kind is None


def test_parse_reference_without_fence_uses_whole_text():
    parsed = parse_reference("hello {um} there")
    assert [(r.w, r.kind) for r in parsed] == [("hello", None), ("um", "um"), ("there", None)]


def test_shipped_script_is_well_formed():
    parsed = parse_reference(SCRIPT_PATH.read_text())
    assert 150 <= len(parsed) <= 175
    kinds = [r.kind for r in parsed if r.kind in {"um", "uh"}]
    assert len(kinds) >= 8
    assert {"you know", "like", "so"} <= {r.kind for r in parsed}


def test_perfect_hypothesis_scores_full_recall_and_precision():
    result = score(ref(), hyp_from(ref()))
    assert result["um_uh"]["recall"] == 1.0
    assert result["um_uh"]["precision"] == 1.0
    assert result["gate_pass"]
    assert result["by_kind"]["you know"] == {"reference": 1, "recalled": 1, "recall": 1.0}


def test_suppressed_fillers_fail_the_gate():
    result = score(ref(), hyp_from(ref(), drop={"um", "uh"}))
    assert result["um_uh"]["recall"] == 0.0
    assert result["um_uh"]["precision"] is None
    assert not result["gate_pass"]


def test_three_of_four_fails_the_gate():
    base = ref()
    fillers = [r for r in base if r.kind in {"um", "uh"}]
    assert len(fillers) == 4
    without_one = [r for r in base if r is not fillers[0]]
    result = score(base, hyp_from(without_one))
    assert result["um_uh"]["recall"] == 0.75
    assert not result["gate_pass"]


def test_exactly_eighty_percent_passes():
    reference = parse_reference("a {um} b {uh} c {um} d {uh} e {um} f")
    fillers = [r for r in reference if r.kind in {"um", "uh"}]
    without_one = [r for r in reference if r is not fillers[0]]
    result = score(reference, hyp_from(without_one))
    assert result["um_uh"]["recall"] == 0.8
    assert result["gate_pass"]


def test_um_and_uh_are_interchangeable_for_matching():
    reference = parse_reference("a {um} b")
    result = score(reference, words("a", "uh", "b"))
    assert result["um_uh"]["recall"] == 1.0


def test_hallucinated_filler_lowers_precision_not_recall():
    reference = parse_reference("a {um} b c")
    result = score(reference, words("a", "um", "b", "uh", "c"))
    assert result["um_uh"]["recall"] == 1.0
    assert result["um_uh"]["precision"] == 0.5


def test_no_reference_fillers_never_passes():
    result = score(parse_reference("just words"), words("just", "words"))
    assert result["um_uh"]["recall"] is None
    assert not result["gate_pass"]


def test_multiword_filler_needs_all_words():
    reference = parse_reference("a {you know} b")
    assert score(reference, words("a", "you", "b"))["by_kind"]["you know"]["recalled"] == 0
    assert score(reference, words("a", "you", "know", "b"))["by_kind"]["you know"]["recalled"] == 1


def test_group_tokens_joins_subword_pieces():
    tokens = [(" hel", 0, 100), ("lo", 100, 200), (",", 200, 210), (" um", 500, 700)]
    assert group_tokens(tokens) == [Word("hello", 0, 210), Word("um", 500, 700)]


def test_group_tokens_handles_sentencepiece_marker_and_empty_words():
    tokens = [("▁so", 0, 100), (" .", 100, 120), ("▁go", 200, 300)]
    assert [w.w for w in group_tokens(tokens)] == ["so", "go"]


def test_monotonic_timings_pass():
    assert timing_violations(words("a", "b", "c")) == []


def test_empty_timings_are_a_violation():
    assert timing_violations([]) == ["no word timings"]


def test_backwards_timings_are_reported():
    bad = [Word("a", 0, 100), Word("b", 50, 200), Word("c", 300, 250), Word("d", 100, 120)]
    problems = timing_violations(bad)
    assert any("word 2" in p and "end before start" in p for p in problems)
    assert any("word 3" in p and "start before previous start" in p for p in problems)
    assert any("word 3" in p and "end before previous end" in p for p in problems)


def test_overlapping_but_ordered_words_are_allowed():
    assert timing_violations([Word("a", 0, 300), Word("b", 200, 500)]) == []


def whisper_json():
    def tok(text, a, b):
        return {"text": text, "offsets": {"from": a, "to": b}}

    return {
        "transcription": [
            {
                "tokens": [
                    tok("[_BEG_]", 0, 0),
                    tok(" So", 0, 300),
                    tok(" um", 300, 600),
                    tok(",", 600, 610),
                    tok(" let", 700, 900),
                    tok("[_TT_50]", 900, 900),
                ]
            }
        ]
    }


def test_whisper_words_skip_special_tokens():
    assert whisper_words(whisper_json()) == [
        Word("so", 0, 300),
        Word("um", 300, 610),
        Word("let", 700, 900),
    ]


def test_non_contradiction_ignores_filled_pauses():
    parakeet = words("so", "let", "me")
    whisper = words("so", "um", "let", "me")
    result = non_contradiction(parakeet, whisper)
    assert result["non_filler_agreement"] == 1.0
    assert result["parakeet_filled_pauses"] == 0
    assert result["whisper_filled_pauses"] == 1
    assert result["pass"]


def test_non_contradiction_flags_different_words():
    result = non_contradiction(words("a", "b", "c", "d"), words("w", "x", "y", "z"))
    assert not result["pass"]


def test_evaluate_includes_whisper_sections_only_when_given():
    hyp = hyp_from(ref())
    assert "whisper_score" not in evaluate(ref(), hyp, None)
    full = evaluate(ref(), hyp, hyp)
    assert full["timing_monotonic"]
    assert full["whisper_non_contradiction"]["pass"]


def test_cli_exit_code_follows_gate(tmp_path, capsys):
    ref_path = tmp_path / "ref.md"
    ref_path.write_text(REF_TEXT)
    good = tmp_path / "good.json"
    good.write_text(json.dumps([w.__dict__ for w in hyp_from(ref())]))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([w.__dict__ for w in hyp_from(ref(), drop={"um", "uh"})]))
    assert main(["--hyp", str(good), "--ref", str(ref_path)]) == 0
    assert json.loads(capsys.readouterr().out)["score"]["gate_pass"]
    assert main(["--hyp", str(bad), "--ref", str(ref_path)]) == 1

import pytest

from bench import llm_common as lc

pytestmark = pytest.mark.unit

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                  1689396.
"Translation faults":                   157937390610.
Pageins:                                   959533953.
Pageouts:                                      14780.
Swapins:                                     2587504.
Swapouts:                                    3797651.
"""


def test_parse_vm_stat_reads_counters_and_page_size():
    values = lc.parse_vm_stat(VM_STAT)
    assert values["page_size"] == 16384
    assert values["pages_free"] == 1689396
    assert values["swapouts"] == 3797651
    assert values["translation_faults"] == 157937390610


def test_summarize_empty_and_filled():
    assert lc.summarize([]) == {"n": 0}
    stats = lc.summarize([10.0, 20.0, 30.0])
    assert stats["n"] == 3
    assert stats["p50"] == 20.0
    assert stats["max"] == 30.0


def test_toks_per_s_uses_slow_tail_for_p95():
    rates = lc.toks_per_s([10.0] * 95 + [40.0] * 5)
    assert rates["mean_tok_s"] == pytest.approx(100 / 1.15)
    assert rates["min_tok_s"] == pytest.approx(25.0)
    assert rates["tok_s_at_p95_latency"] == pytest.approx(
        1000 / lc.percentile([10.0] * 95 + [40.0] * 5, 95)
    )


@pytest.mark.parametrize(
    ("text", "ready"),
    [
        ("Sure, let's start.", True),
        ("Is that right?", True),
        ("Version 3.", False),
        ("and then we", False),
        ("one two three four five six seven eight,", True),
        ("one two,", False),
        ("", False),
    ],
)
def test_clause_ready(text, ready):
    assert lc.clause_ready(text) is ready


def test_qwen_format_matches_chatml():
    fmt = lc.FORMATS["qwen36"]
    assert fmt.generation_prompt("off") == "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert fmt.generation_prompt("low") == "<|im_start|>assistant\n<think>\n"
    assert fmt.assistant("Hi") == "<|im_start|>assistant\nHi<|im_end|>\n"
    assert fmt.user("Hi") == "<|im_start|>user\nHi<|im_end|>\n"


def test_gpt_oss_off_skips_analysis_and_maps_effort_in_system_message():
    fmt = lc.FORMATS["gpt-oss"]
    assert fmt.generation_prompt("off").endswith("<|channel|>final<|message|>")
    assert fmt.generation_prompt("high") == "<|start|>assistant"
    assert "Reasoning: low" in fmt.system("S", "off")
    assert "Reasoning: high" in fmt.system("S", "high")
    assert fmt.system("S", "low") != fmt.system("S", "high")


def test_turn_result_splits_think_and_content_latencies():
    turn = lc.TurnResult(
        tokens=[1, 2, 3, 4],
        times=[0.0, 0.01, 0.03, 0.04],
        is_content=[False, False, True, True],
    )
    assert turn.think_tokens == 2
    assert turn.content_tokens == 2
    assert turn.think_latencies_ms() == pytest.approx([10.0])
    assert turn.content_latencies_ms() == pytest.approx([10.0])
    assert turn.first_content_s() == pytest.approx(0.03)

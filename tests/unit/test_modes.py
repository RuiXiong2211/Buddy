from dataclasses import FrozenInstanceError
from typing import Any, cast

import pytest

from voice_agent.config import DEFAULT_MODES_PATH, load_modes

pytestmark = pytest.mark.unit


def test_shipped_modes_yaml_loads_system_design_and_toastmasters():
    modes = load_modes(DEFAULT_MODES_PATH)
    assert set(modes.keys()) == {"system_design", "toastmasters"}

    sd = modes["system_design"]
    assert sd.live_turn_taking == "conversational"
    assert sd.opening_turn is True
    assert sd.live_reasoning == "off"
    assert sd.final_reasoning == "high"
    assert sd.target_s == 3600
    assert sd.wrap_up_at_s == 3300
    assert sd.vad_hangover_ms == 700
    assert sd.barge_in_open_ms == 200
    assert sd.barge_in_headphones_ms == 100
    assert sd.max_live_tokens == 110
    assert sd.summary_template == "system_design_6axis_rubric"
    assert {
        "Kafka",
        "Kubernetes",
        "gRPC",
        "CQRS",
        "Cassandra",
        "Redis",
        "sharding",
        "idempotency",
    } <= set(sd.hotwords)

    tm = modes["toastmasters"]
    assert tm.live_turn_taking == "listen_only_until_end"
    assert tm.opening_turn is False
    assert tm.delivery_metrics_enabled is True
    assert tm.vad_hangover_ms == 600
    assert tm.default_mode_config["target_min_s"] == 300
    assert tm.default_mode_config["target_mid_s"] == 360
    assert tm.default_mode_config["target_max_s"] == 420
    assert tm.default_mode_config["timing_chimes"] is False
    assert tm.spoken_eval_template == "toastmasters_spoken_crc_evaluation"
    assert tm.final_summary_template == "toastmasters_written_crc_deep_eval"
    assert len(tm.hotwords) > 0


def test_loaded_modes_and_entries_are_immutable():
    modes = load_modes()
    with pytest.raises(TypeError):
        cast(Any, modes)["other"] = modes["system_design"]
    with pytest.raises(FrozenInstanceError):
        cast(Any, modes["system_design"]).max_live_tokens = 999
    with pytest.raises(TypeError):
        cast(Any, modes["toastmasters"].default_mode_config)["target_min_s"] = 1


def test_rejects_invalid_wrap_up_above_target(tmp_path):
    bad = tmp_path / "modes.yaml"
    bad.write_text(
        """
modes:
  system_design:
    live_turn_taking: conversational
    retrieval_enabled: false
    delivery_metrics_enabled: false
    live_reasoning: "off"
    final_reasoning: "high"
    final_max_thinking_tokens: 2048
    final_max_context_tokens: 16000
    target_s: 3600
    wrap_up_at_s: 3600
    vad_hangover_ms: 380
    barge_in_open_ms: 200
    barge_in_headphones_ms: 100
    max_live_tokens: 110
    system_prompt: hello
"""
    )
    with pytest.raises(ValueError, match="wrap_up_at_s"):
        load_modes(bad)


def test_rejects_missing_top_level_modes_key(tmp_path):
    bad = tmp_path / "modes.yaml"
    bad.write_text("other: {}\n")
    with pytest.raises(ValueError):
        load_modes(bad)


def test_opening_turn_defaults_to_false_and_rejects_non_bool(tmp_path):
    omitted = tmp_path / "omitted.yaml"
    omitted.write_text(
        """
modes:
  custom:
    live_turn_taking: conversational
    retrieval_enabled: false
    delivery_metrics_enabled: false
    live_reasoning: "off"
    final_reasoning: "high"
    final_max_thinking_tokens: 2048
    final_max_context_tokens: 16000
    vad_hangover_ms: 380
    barge_in_open_ms: 200
    barge_in_headphones_ms: 100
    max_live_tokens: 110
    system_prompt: hello
"""
    )
    loaded = load_modes(omitted)
    assert loaded["custom"].opening_turn is False

    invalid = tmp_path / "invalid.yaml"
    invalid.write_text(
        """
modes:
  custom:
    live_turn_taking: conversational
    opening_turn: "yes"
    retrieval_enabled: false
    delivery_metrics_enabled: false
    live_reasoning: "off"
    final_reasoning: "high"
    final_max_thinking_tokens: 2048
    final_max_context_tokens: 16000
    vad_hangover_ms: 380
    barge_in_open_ms: 200
    barge_in_headphones_ms: 100
    max_live_tokens: 110
    system_prompt: hello
"""
    )
    with pytest.raises(ValueError, match="opening_turn"):
        load_modes(invalid)

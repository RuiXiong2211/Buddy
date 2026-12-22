from typing import Any

import pytest

from voice_agent.config.modes import load_modes, load_personas
from voice_agent.http.ws_helpers import allows_topic_repeat, mode_with_persona_and_topic
from voice_agent.session.drill import MAX_DRILL_TEXT_CHARS, mode_with_drill, parse_drill
from voice_agent.session.turn_context import TIME_UP_CLOSING_LINE, time_up_closing_line

DRILL: dict[str, Any] = {
    "task": "Derive peak QPS for {one} garage.",
    "success": "States every assumption.",
    "minutes": 10,
}


def test_drill_replaces_the_interview_prompt_and_time_limit():
    base = load_modes()["system_design"]
    mode = mode_with_drill(base, {"drill": DRILL})
    assert DRILL["task"] in mode.system_prompt
    assert DRILL["success"] in mode.system_prompt
    assert "Stage 1" not in mode.system_prompt
    assert (mode.target_s, mode.wrap_up_at_s) == (600, 540)
    assert (base.target_s, base.wrap_up_at_s) == (3600, 3300)


def test_drill_keeps_persona_and_topic():
    persona = load_personas()["strict"]
    mode = mode_with_persona_and_topic(
        load_modes()["system_design"], persona, "Drill: QPS", {"drill": DRILL}
    )
    assert persona.style_prompt in mode.system_prompt
    assert mode.system_prompt.endswith("Interview topic: Drill: QPS")
    assert mode.tts_voice == persona.voice


def test_drill_is_ignored_outside_system_design():
    base = load_modes()["toastmasters"]
    assert mode_with_drill(base, {"drill": DRILL}) is base


@pytest.mark.parametrize(
    "raw",
    [
        None,
        "text",
        {},
        {"task": "", "minutes": 10},
        {"task": 5, "minutes": 10},
        {"task": "Do it", "minutes": "10"},
        {"task": "Do it", "minutes": True},
        {"task": "Do it"},
    ],
)
def test_invalid_drill_falls_back_to_a_full_interview(raw):
    base = load_modes()["system_design"]
    assert parse_drill({"drill": raw}) is None
    assert mode_with_drill(base, {"drill": raw}) is base


@pytest.mark.parametrize(("minutes", "expected"), [(1, 5), (12, 12), (900, 60)])
def test_drill_minutes_are_clamped(minutes, expected):
    drill = parse_drill({"drill": {"task": "Do it", "minutes": minutes}})
    assert drill is not None
    assert drill.minutes == expected


def test_drill_text_is_flattened_and_capped():
    drill = parse_drill({"drill": {"task": "a\n\nb " + "x" * 2000, "minutes": 10}})
    assert drill is not None
    assert drill.task.startswith("a b x")
    assert len(drill.task) == MAX_DRILL_TEXT_CHARS


def test_repeat_needs_an_explicit_true():
    assert allows_topic_repeat({"allow_repeat": True})
    assert not allows_topic_repeat({"allow_repeat": "yes"})
    assert not allows_topic_repeat({})


def test_time_up_line_names_the_real_limit():
    assert time_up_closing_line(3600) == TIME_UP_CLOSING_LINE
    assert time_up_closing_line(None) == TIME_UP_CLOSING_LINE
    assert "10 minutes" in time_up_closing_line(600)
    assert "hour" not in time_up_closing_line(600)

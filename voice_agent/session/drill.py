from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from voice_agent.config.modes import ModeConfig

MIN_DRILL_MINUTES = 5
MAX_DRILL_MINUTES = 60
MAX_DRILL_TEXT_CHARS = 600
DRILL_WRAP_UP_LEAD_S = 60

DRILL_SYSTEM_PROMPT = (
    "You are a Staff Systems Engineer coaching a candidate through one short voice drill. "
    "It is not a full interview.\n"
    "You are speaking aloud: reply in 1 to 3 short spoken sentences, with no markdown, no lists, "
    "no code, and no symbols read out letter by letter.\n"
    "The drill lasts about {minutes} minutes and covers only this task: {task}\n"
    "{success}"
    "Open by stating the task in one or two sentences and ask the candidate to start. Do not say "
    "you are ready. Stay on this task and do not move on to other interview stages. Push for "
    "numbers, specifics and reasons. Once the candidate has met the goal, change one assumption "
    "and ask them to work through it again. Never answer for the candidate; if they ask for a "
    "hint, give one small nudge. In each reply, acknowledge their last point in a few words, then "
    "ask exactly one question."
)


@dataclass(frozen=True, slots=True)
class Drill:
    task: str
    success: str
    minutes: int


def _clean_text(value: object) -> str:
    return " ".join(value.split())[:MAX_DRILL_TEXT_CHARS] if isinstance(value, str) else ""


def parse_drill(mode_cfg: Mapping[str, Any] | None) -> Drill | None:
    raw = (mode_cfg or {}).get("drill")
    if not isinstance(raw, Mapping):
        return None
    task = _clean_text(raw.get("task"))
    minutes = raw.get("minutes")
    if not task or isinstance(minutes, bool) or not isinstance(minutes, int):
        return None
    clamped = min(MAX_DRILL_MINUTES, max(MIN_DRILL_MINUTES, minutes))
    return Drill(task=task, success=_clean_text(raw.get("success")), minutes=clamped)


def mode_with_drill(mode: ModeConfig, mode_cfg: Mapping[str, Any] | None) -> ModeConfig:
    drill = parse_drill(mode_cfg)
    if drill is None or mode.name != "system_design":
        return mode
    success = f"The candidate succeeds when: {drill.success}\n" if drill.success else ""
    target_s = drill.minutes * 60
    return replace(
        mode,
        system_prompt=DRILL_SYSTEM_PROMPT.format(
            minutes=drill.minutes, task=drill.task, success=success
        ),
        target_s=target_s,
        wrap_up_at_s=target_s - DRILL_WRAP_UP_LEAD_S,
    )

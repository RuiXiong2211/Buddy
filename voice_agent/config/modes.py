from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

DEFAULT_MODES_PATH = Path(__file__).resolve().parents[2] / "modes.yaml"
DEFAULT_PERSONA_ID = "neutral"

_VALID_TURN_TAKING = frozenset(("conversational", "listen_only_until_end"))
_VALID_REASONING = frozenset(("off", "low", "high"))
_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class ModeConfig:
    name: str
    live_turn_taking: str
    retrieval_enabled: bool
    delivery_metrics_enabled: bool
    live_reasoning: str
    final_reasoning: str
    final_max_thinking_tokens: int
    final_max_context_tokens: int
    vad_hangover_ms: int
    barge_in_open_ms: int
    barge_in_headphones_ms: int
    max_live_tokens: int
    system_prompt: str
    opening_turn: bool = False
    hotwords: tuple[str, ...] = ()
    target_s: int | None = None
    wrap_up_at_s: int | None = None
    eval_spoken_reasoning: str | None = None
    eval_spoken_max_thinking_tokens: int | None = None
    eval_spoken_max_tokens: int | None = None
    summary_template: str | None = None
    spoken_eval_template: str | None = None
    final_summary_template: str | None = None
    default_mode_config: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)
    tts_voice: str | None = None
    tts_speed: float | None = None


@dataclass(frozen=True, slots=True)
class PersonaConfig:
    id: str
    label: str
    description: str
    style_prompt: str
    voice: str
    speed: float = 1.0


def _require_int(raw: Mapping[str, Any], key: str, mode: str) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"mode {mode!r}: {key} must be a positive int")
    return value


def _optional_int(raw: Mapping[str, Any], key: str, mode: str) -> int | None:
    if key not in raw or raw[key] is None:
        return None
    return _require_int(raw, key, mode)


def _require_bool(raw: Mapping[str, Any], key: str, mode: str) -> bool:
    value = raw.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"mode {mode!r}: {key} must be a bool")
    return value


def _optional_bool(raw: Mapping[str, Any], key: str, mode: str, *, default: bool = False) -> bool:
    if key not in raw or raw[key] is None:
        return default
    return _require_bool(raw, key, mode)


def _require_str(raw: Mapping[str, Any], key: str, mode: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"mode {mode!r}: {key} must be a non-empty string")
    return value.strip()


def _optional_str(raw: Mapping[str, Any], key: str, mode: str) -> str | None:
    if key not in raw or raw[key] is None:
        return None
    return _require_str(raw, key, mode)


def _parse_hotwords(raw: Mapping[str, Any], mode: str) -> tuple[str, ...]:
    items = raw.get("hotwords", ())
    if not isinstance(items, list | tuple):
        raise ValueError(f"mode {mode!r}: hotwords must be a list of strings")
    result: list[str] = []
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"mode {mode!r}: hotword must be a non-empty string")
        result.append(item.strip())
    return tuple(result)


def _parse_default_mode_config(raw: Mapping[str, Any], mode: str) -> Mapping[str, Any]:
    cfg = raw.get("default_mode_config")
    if cfg is None:
        return _EMPTY_MAPPING
    if not isinstance(cfg, Mapping):
        raise ValueError(f"mode {mode!r}: default_mode_config must be a mapping")
    return MappingProxyType(dict(cfg))


def _parse_mode(name: str, raw: Any) -> ModeConfig:
    if not isinstance(raw, Mapping):
        raise ValueError(f"mode {name!r} must be a mapping")
    turn_taking = _require_str(raw, "live_turn_taking", name)
    if turn_taking not in _VALID_TURN_TAKING:
        raise ValueError(f"mode {name!r}: invalid live_turn_taking {turn_taking!r}")
    live_reasoning = _require_str(raw, "live_reasoning", name)
    final_reasoning = _require_str(raw, "final_reasoning", name)
    eval_spoken_reasoning = _optional_str(raw, "eval_spoken_reasoning", name)
    for field_name, level in (
        ("live_reasoning", live_reasoning),
        ("final_reasoning", final_reasoning),
        ("eval_spoken_reasoning", eval_spoken_reasoning),
    ):
        if level is not None and level not in _VALID_REASONING:
            raise ValueError(f"mode {name!r}: invalid {field_name} {level!r}")
    target_s = _optional_int(raw, "target_s", name)
    wrap_up_at_s = _optional_int(raw, "wrap_up_at_s", name)
    if target_s is not None and wrap_up_at_s is not None and wrap_up_at_s >= target_s:
        raise ValueError(f"mode {name!r}: wrap_up_at_s must be less than target_s")
    return ModeConfig(
        name=name,
        live_turn_taking=turn_taking,
        retrieval_enabled=_require_bool(raw, "retrieval_enabled", name),
        delivery_metrics_enabled=_require_bool(raw, "delivery_metrics_enabled", name),
        live_reasoning=live_reasoning,
        final_reasoning=final_reasoning,
        final_max_thinking_tokens=_require_int(raw, "final_max_thinking_tokens", name),
        final_max_context_tokens=_require_int(raw, "final_max_context_tokens", name),
        vad_hangover_ms=_require_int(raw, "vad_hangover_ms", name),
        barge_in_open_ms=_require_int(raw, "barge_in_open_ms", name),
        barge_in_headphones_ms=_require_int(raw, "barge_in_headphones_ms", name),
        max_live_tokens=_require_int(raw, "max_live_tokens", name),
        system_prompt=_require_str(raw, "system_prompt", name),
        opening_turn=_optional_bool(raw, "opening_turn", name, default=False),
        hotwords=_parse_hotwords(raw, name),
        target_s=target_s,
        wrap_up_at_s=wrap_up_at_s,
        eval_spoken_reasoning=eval_spoken_reasoning,
        eval_spoken_max_thinking_tokens=_optional_int(raw, "eval_spoken_max_thinking_tokens", name),
        eval_spoken_max_tokens=_optional_int(raw, "eval_spoken_max_tokens", name),
        summary_template=_optional_str(raw, "summary_template", name),
        spoken_eval_template=_optional_str(raw, "spoken_eval_template", name),
        final_summary_template=_optional_str(raw, "final_summary_template", name),
        default_mode_config=_parse_default_mode_config(raw, name),
    )


def _parse_persona(raw: Any, index: int) -> PersonaConfig:
    if not isinstance(raw, Mapping):
        raise ValueError(f"persona[{index}] must be a mapping")
    raw_id = raw.get("id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError(f"persona[{index}]: id must be a non-empty string")
    pid = raw_id.strip()
    label = _require_str(raw, "label", pid)
    description = _require_str(raw, "description", pid)
    raw_style = raw.get("style_prompt")
    if not isinstance(raw_style, str):
        raise ValueError(f"persona {pid!r}: style_prompt must be a string")
    style_prompt = raw_style.strip()
    if pid != DEFAULT_PERSONA_ID and not style_prompt:
        raise ValueError(f"persona {pid!r}: style_prompt must be a non-empty string")
    voice = _require_str(raw, "voice", pid)
    raw_speed = raw.get("speed", 1.0)
    if (
        isinstance(raw_speed, bool)
        or not isinstance(raw_speed, int | float)
        or float(raw_speed) <= 0.0
    ):
        raise ValueError(f"persona {pid!r}: speed must be a positive number")
    return PersonaConfig(
        id=pid,
        label=label,
        description=description,
        style_prompt=style_prompt,
        voice=voice,
        speed=float(raw_speed),
    )


def load_personas(path: Path = DEFAULT_MODES_PATH) -> Mapping[str, PersonaConfig]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not isinstance(data.get("personas"), list):
        raise ValueError("modes file must contain a top-level 'personas' list")
    raw_list = data["personas"]
    if not raw_list:
        raise ValueError("personas list must not be empty")
    parsed: dict[str, PersonaConfig] = {}
    for index, raw in enumerate(raw_list):
        persona = _parse_persona(raw, index)
        if persona.id in parsed:
            raise ValueError(f"duplicate persona id {persona.id!r}")
        parsed[persona.id] = persona
    if DEFAULT_PERSONA_ID not in parsed:
        raise ValueError(f"personas must include default persona {DEFAULT_PERSONA_ID!r}")
    return MappingProxyType(parsed)


def load_modes(path: Path = DEFAULT_MODES_PATH) -> Mapping[str, ModeConfig]:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or not isinstance(data.get("modes"), Mapping):
        raise ValueError("modes file must contain a top-level 'modes' mapping")
    parsed: dict[str, ModeConfig] = {}
    for name, raw in data["modes"].items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("mode name must be a non-empty string")
        parsed[name] = _parse_mode(name, raw)
    return MappingProxyType(parsed)

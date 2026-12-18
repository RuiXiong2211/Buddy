import json
import os
from pathlib import Path
from typing import Any, TypeGuard

from voice_agent.fsutil import atomic_write_json

ALLOWED_IDLE_UNLOAD_S: tuple[int, ...] = (0, 300, 900, 1800, 3600)
DEFAULT_IDLE_UNLOAD_S = 900
IDLE_UNLOAD_ENV = "VOICE_AGENT_IDLE_UNLOAD_S"
START_UNLOADED_ENV = "VOICE_AGENT_START_UNLOADED"
SETTINGS_FILENAME = "settings.json"
PRIVATE_FILE_MODE = 0o600


def is_valid_idle_unload_s(value: Any) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value in ALLOWED_IDLE_UNLOAD_S


def read_idle_unload_default_s() -> int:
    raw = os.environ.get(IDLE_UNLOAD_ENV, "").strip()
    if not raw:
        return DEFAULT_IDLE_UNLOAD_S
    try:
        parsed = int(raw)
    except ValueError:
        return DEFAULT_IDLE_UNLOAD_S
    return parsed if parsed >= 0 else DEFAULT_IDLE_UNLOAD_S


def is_start_unloaded_env() -> bool:
    return os.environ.get(START_UNLOADED_ENV, "").strip().lower() in ("1", "true", "yes")


def settings_path(data_dir: Path) -> Path:
    return data_dir / SETTINGS_FILENAME


def load_settings(data_dir: Path) -> dict[str, Any]:
    path = settings_path(data_dir)
    if not path.is_file():
        return {}
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return dict(parsed) if isinstance(parsed, dict) else {}


def load_idle_unload_s(data_dir: Path, default_s: int) -> int:
    raw = load_settings(data_dir).get("idle_unload_s")
    if is_valid_idle_unload_s(raw):
        return int(raw)
    return default_s


def save_idle_unload_s(data_dir: Path, idle_unload_s: int) -> dict[str, Any]:
    if not is_valid_idle_unload_s(idle_unload_s):
        raise ValueError(f"idle_unload_s must be one of {ALLOWED_IDLE_UNLOAD_S}")
    data = load_settings(data_dir)
    data["idle_unload_s"] = idle_unload_s
    target = settings_path(data_dir)
    atomic_write_json(target, data, indent=2)
    os.chmod(target, PRIVATE_FILE_MODE)
    return data

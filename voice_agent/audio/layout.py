import json
import re
from pathlib import Path
from typing import Any

from voice_agent.fsutil import atomic_write_json

AUDIO_DIRNAME = "audio"
INDEX_NAME = "index.json"
OPUS_NAME = "conversation.opus"
OPUS_TMP_NAME = "conversation.opus.tmp"
USER = "user"
AGENT = "agent"
STREAM_RATES = {USER: 16000, AGENT: 24000}
MIX_RATE = 24000
SEGMENT_RE = re.compile(r"^(user|agent)_(\d{4,})\.wav$")
_INT_KEYS = ("segment", "rate", "start_session_ms", "samples")
_OPTIONAL_INT_KEYS = ("turn_id", "turn_offset_ms", "played_ms", "clip_samples")


def segment_filename(stream: str, num: int) -> str:
    return f"{stream}_{num:04d}.wav"


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _clean_segment(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict) or raw.get("stream") not in STREAM_RATES:
        return None
    if not all(_is_int(raw.get(key)) for key in _INT_KEYS):
        return None
    seg: dict[str, Any] = {"stream": raw["stream"], "closed": bool(raw.get("closed"))}
    seg.update({key: raw[key] for key in _INT_KEYS})
    seg.update({key: raw[key] for key in _OPTIONAL_INT_KEYS if _is_int(raw.get(key))})
    return seg


def empty_index() -> dict[str, Any]:
    return {"version": 1, "compressed": False, "segments": []}


def read_index(audio_dir: Path) -> dict[str, Any]:
    try:
        raw = json.loads((audio_dir / INDEX_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return empty_index()
    if not isinstance(raw, dict) or not isinstance(raw.get("segments"), list):
        return empty_index()
    segments = [seg for seg in map(_clean_segment, raw["segments"]) if seg is not None]
    segments.sort(key=lambda seg: seg["segment"])
    return {"version": 1, "compressed": bool(raw.get("compressed")), "segments": segments}


def write_index(audio_dir: Path, index: dict[str, Any]) -> None:
    atomic_write_json(audio_dir / INDEX_NAME, index, indent=2)


def segment_path(audio_dir: Path, seg: dict[str, Any]) -> Path:
    return audio_dir / segment_filename(seg["stream"], seg["segment"])


def wav_files(audio_dir: Path) -> list[Path]:
    if not audio_dir.is_dir():
        return []
    return sorted(p for p in audio_dir.iterdir() if SEGMENT_RE.fullmatch(p.name))


def has_wavs(audio_dir: Path) -> bool:
    return bool(wav_files(audio_dir))


def effective_samples(seg: dict[str, Any]) -> int:
    clip = seg.get("clip_samples")
    return seg["samples"] if clip is None else max(0, min(seg["samples"], clip))


def segment_end_ms(seg: dict[str, Any]) -> int:
    return seg["start_session_ms"] + effective_samples(seg) * 1000 // seg["rate"]

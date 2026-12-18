import contextlib
import logging
from pathlib import Path
from typing import Any

from voice_agent.audio.layout import (
    INDEX_NAME,
    OPUS_NAME,
    OPUS_TMP_NAME,
    SEGMENT_RE,
    STREAM_RATES,
    read_index,
    wav_files,
    write_index,
)
from voice_agent.audio.mix import plan_timeline
from voice_agent.audio.wav import repair_wav

logger = logging.getLogger(__name__)


def _repair_files(audio_dir: Path, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_num = {seg["segment"]: seg for seg in segments}
    kept: dict[int, dict[str, Any]] = {}
    for path in wav_files(audio_dir):
        match = SEGMENT_RE.fullmatch(path.name)
        assert match is not None
        stream, num = match.group(1), int(match.group(2))
        seg = by_num.get(num)
        samples = repair_wav(path, STREAM_RATES[stream]) if seg is not None else None
        if seg is None or seg["stream"] != stream or samples is None or samples == 0:
            logger.warning("removing unusable audio segment %s", path)
            path.unlink(missing_ok=True)
            continue
        seg["samples"], seg["closed"] = samples, True
        kept[num] = seg
    return list(kept.values())


def _wav_summary(audio_dir: Path, index: dict[str, Any]) -> dict[str, Any]:
    timeline = plan_timeline(audio_dir, index)
    size = sum(p.path.stat().st_size for p in (*timeline.user, *timeline.agent))
    return {
        "has_wavs": True,
        "recorded": timeline.total_frames > 0,
        "duration_ms": timeline.duration_ms,
        "bytes": size,
    }


def recover_audio_dir(audio_dir: Path) -> dict[str, Any] | None:
    if not audio_dir.is_dir():
        return None
    with contextlib.suppress(OSError):
        (audio_dir / OPUS_TMP_NAME).unlink(missing_ok=True)
    index = read_index(audio_dir)
    if index["compressed"] and (audio_dir / OPUS_NAME).is_file():
        for path in wav_files(audio_dir):
            path.unlink(missing_ok=True)
        return {"has_wavs": False, "recorded": True, "duration_ms": 0, "bytes": 0}
    index["compressed"] = False
    index["segments"] = _repair_files(audio_dir, index["segments"])
    if (audio_dir / INDEX_NAME).exists() or index["segments"]:
        write_index(audio_dir, index)
    if not wav_files(audio_dir):
        return {"has_wavs": False, "recorded": False, "duration_ms": 0, "bytes": 0}
    return _wav_summary(audio_dir, index)

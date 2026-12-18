import asyncio
import json
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np
import pytest

from voice_agent.audio.compress import AudioCompressor, compress_audio_dir
from voice_agent.audio.ffmpeg_tools import CompressionError, FfmpegTools
from voice_agent.audio.layout import OPUS_NAME, OPUS_TMP_NAME, read_index, wav_files
from voice_agent.audio.session_audio import SessionAudioWriter
from voice_agent.storage import SCHEMA_VERSION, SessionStore

pytestmark = pytest.mark.unit

SID = "20261210T100000Z-abc123"


def _tone(ms: int, rate: int, freq: float = 440.0, amp: float = 6000.0) -> bytes:
    t = np.arange(ms * rate // 1000) / rate
    return (np.sin(2 * np.pi * freq * t) * amp).astype("<i2").tobytes()


def _record_audio(audio_dir: Path, *, user_ms: int = 1500, agent_ms: int = 1500) -> None:
    writer = SessionAudioWriter(audio_dir, min_free_bytes=0)
    assert writer.start()
    writer.write_user(_tone(user_ms, 16000), 0)
    writer.write_agent(_tone(agent_ms, 24000, 660.0), 1000, turn_id=1, turn_offset_ms=0)
    writer.close()


def _seed(store: SessionStore, *, status: str = "ended") -> Path:
    store.save_session(
        {
            "schema_version": SCHEMA_VERSION,
            "id": SID,
            "mode": "system_design",
            "title": "t",
            "topic": "t",
            "started_at": "2026-12-10T10:00:00Z",
            "ended_at": "2026-12-10T10:05:00Z",
            "active_duration_ms": 2500,
            "status": status,
            "turns": 0,
            "transcript": [],
            "audio": {
                "recorded": True,
                "duration_ms": 2500,
                "bytes": 1,
                "compression": {"status": "pending"},
            },
        }
    )
    audio_dir = store.sessions_dir / SID / "audio"
    _record_audio(audio_dir)
    return audio_dir


class FakeTools:
    def __init__(self, audio_dir: Path, *, duration_ms: int | None = None, decodes: bool = True):
        self.audio_dir = audio_dir
        self.events: list[str] = []
        self.duration = duration_ms
        self.decode_ok = decodes
        self.pcm_bytes = 0
        self.encode_error: Exception | None = None

    def encode(self, out, pcm, cancel, should_wait):
        self.events.append("encode")
        self.pcm_bytes = 0
        for chunk in pcm:
            self.pcm_bytes += len(chunk)
        if self.encode_error is not None:
            raise self.encode_error
        out.write_bytes(b"OggS-fake")
        out.chmod(0o644)

    def duration_ms(self, path):
        self.events.append(f"probe wavs={len(wav_files(self.audio_dir))}")
        assert path.name == OPUS_TMP_NAME
        return self.duration if self.duration is not None else round(self.pcm_bytes / 4 / 24)

    def decodes(self, path):
        self.events.append(f"decode final={(self.audio_dir / OPUS_NAME).exists()}")
        return self.decode_ok


def test_gate_runs_in_order_and_deletes_wavs_only_after_verified_rename(tmp_path):
    store = SessionStore(tmp_path)
    audio_dir = _seed(store)
    tools = FakeTools(audio_dir)
    result = compress_audio_dir(audio_dir, tools, threading.Event(), lambda: False)
    assert tools.events == ["encode", "probe wavs=2", "decode final=False"]
    assert result["duration_ms"] == 2500
    assert (audio_dir / OPUS_NAME).read_bytes() == b"OggS-fake"
    assert (audio_dir / OPUS_NAME).stat().st_mode & 0o777 == 0o600
    assert not (audio_dir / OPUS_TMP_NAME).exists()
    assert wav_files(audio_dir) == []
    index = read_index(audio_dir)
    assert index["compressed"] is True and len(index["segments"]) == 2


@pytest.mark.parametrize("failure", ["duration", "decode", "encode"])
def test_failure_leaves_wavs_untouched_and_cleans_temp(tmp_path, failure):
    store = SessionStore(tmp_path)
    audio_dir = _seed(store)
    before = {p.name: p.read_bytes() for p in wav_files(audio_dir)}
    tools = FakeTools(
        audio_dir,
        duration_ms=2000 if failure == "duration" else None,
        decodes=failure != "decode",
    )
    if failure == "encode":
        tools.encode_error = CompressionError("ffmpeg exploded")
    with pytest.raises(CompressionError):
        compress_audio_dir(audio_dir, tools, threading.Event(), lambda: False)
    assert {p.name: p.read_bytes() for p in wav_files(audio_dir)} == before
    assert not (audio_dir / OPUS_NAME).exists()
    assert not (audio_dir / OPUS_TMP_NAME).exists()
    assert _index(audio_dir)["compressed"] is False


def _audio(store):
    session = store.get_session(SID)
    assert session is not None
    return session["audio"]


def _index(audio_dir):
    index = read_index(audio_dir)
    assert index is not None
    return index


async def test_compressor_records_done_and_failed_status_in_session_json(tmp_path):
    store = SessionStore(tmp_path)
    audio_dir = _seed(store)
    tools = FakeTools(audio_dir, decodes=False)
    compressor = AudioCompressor(store=store, has_live_session=lambda: False, tools=tools)
    compressor.schedule(SID)
    await compressor.wait_idle(5)
    audio = _audio(store)
    assert audio["compression"]["status"] == "failed"
    assert "decode" in audio["compression"]["error"]
    assert len(wav_files(audio_dir)) == 2

    tools.decode_ok = True
    assert await compressor.request_recompress(SID) is True
    await compressor.wait_idle(5)
    audio = _audio(store)
    assert audio["compression"] == {"status": "done"}
    assert audio["recorded"] is True and audio["duration_ms"] == 2500 and audio["bytes"] == 9
    assert audio["formats"] == ["opus"]
    assert await compressor.request_recompress(SID) is False
    await compressor.shutdown()


async def test_startup_resume_retries_sessions_still_holding_wavs(tmp_path):
    store = SessionStore(tmp_path)
    audio_dir = _seed(store)
    tools = FakeTools(audio_dir)
    compressor = AudioCompressor(store=store, has_live_session=lambda: False, tools=tools)
    assert await compressor.resume_pending() == 1
    await compressor.wait_idle(5)
    assert _audio(store)["compression"]["status"] == "done"
    assert await compressor.resume_pending() == 0
    await compressor.shutdown()


async def test_compressor_waits_while_a_live_session_exists(tmp_path):
    store = SessionStore(tmp_path)
    audio_dir = _seed(store)
    live = [True]
    tools = FakeTools(audio_dir)
    compressor = AudioCompressor(
        store=store, has_live_session=lambda: live[0], tools=tools, idle_poll_s=0.01
    )
    compressor.schedule(SID)
    await asyncio.sleep(0.15)
    assert tools.events == []
    live[0] = False
    await compressor.wait_idle(5)
    assert tools.events[0] == "encode"
    await compressor.shutdown()


async def test_cancel_session_drops_queued_job_without_touching_files(tmp_path):
    store = SessionStore(tmp_path)
    audio_dir = _seed(store)
    tools = FakeTools(audio_dir)
    compressor = AudioCompressor(
        store=store, has_live_session=lambda: True, tools=tools, idle_poll_s=0.01
    )
    compressor.schedule(SID)
    assert compressor.is_active(SID)
    await compressor.cancel_session(SID)
    assert not compressor.is_active(SID)
    assert len(wav_files(audio_dir)) == 2
    await compressor.shutdown()


def test_ffmpeg_command_is_niced_and_background(tmp_path):
    tools = FfmpegTools(ffmpeg="/x/ffmpeg", ffprobe="/x/ffprobe", nice=15)
    cmd = tools.encode_command(tmp_path / "out.tmp")
    assert cmd[:3] == ["nice", "-n", "15"]
    assert "libopus" in cmd and "voip" in cmd and "48k" in cmd
    assert cmd[cmd.index("-ar") + 1] == "24000"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_real_ffmpeg_smoke_three_second_stereo_opus(tmp_path):
    store = SessionStore(tmp_path)
    store.save_session(
        {
            "schema_version": SCHEMA_VERSION,
            "id": SID,
            "mode": "system_design",
            "title": "t",
            "topic": "t",
            "started_at": "2026-12-10T10:00:00Z",
            "ended_at": None,
            "active_duration_ms": 0,
            "status": "ended",
            "turns": 0,
            "transcript": [],
        }
    )
    audio_dir = store.sessions_dir / SID / "audio"
    _record_audio(audio_dir, user_ms=3000, agent_ms=2000)
    result = compress_audio_dir(audio_dir, FfmpegTools(), threading.Event(), lambda: False)
    assert wav_files(audio_dir) == []
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=channels,codec_name:format=duration",
            "-of",
            "json",
            str(audio_dir / OPUS_NAME),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(probe.stdout)
    assert info["streams"][0]["channels"] == 2
    assert info["streams"][0]["codec_name"] == "opus"
    assert abs(float(info["format"]["duration"]) * 1000 - 3000) <= 100
    assert abs(result["duration_ms"] - 3000) <= 1

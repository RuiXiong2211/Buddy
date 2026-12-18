import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from voice_agent.audio import session_audio
from voice_agent.audio.layout import OPUS_NAME, read_index, write_index
from voice_agent.audio.mix import plan_timeline, render_pcm
from voice_agent.audio.recovery import recover_audio_dir
from voice_agent.audio.session_audio import SessionAudioWriter

pytestmark = pytest.mark.unit


def _pcm(value: int, ms: int, rate: int) -> bytes:
    return np.full(ms * rate // 1000, value, dtype="<i2").tobytes()


def _writer(tmp_path: Path, **kwargs) -> tuple[SessionAudioWriter, Path, list[dict]]:
    warnings: list[dict] = []
    audio_dir = tmp_path / "audio"
    writer = SessionAudioWriter(audio_dir, warn=warnings.append, min_free_bytes=0, **kwargs)
    assert writer.start()
    return writer, audio_dir, warnings


def _read_wav(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as fh:
        assert fh.getnchannels() == 1
        return fh.getframerate(), np.frombuffer(fh.readframes(fh.getnframes()), dtype="<i2")


def test_lazy_open_shared_segment_numbers_and_valid_wav_files(tmp_path):
    writer, audio_dir, _ = _writer(tmp_path)
    assert audio_dir.stat().st_mode & 0o777 == 0o700
    assert list(audio_dir.iterdir()) == []
    writer.write_user(_pcm(100, 100, 16000), 0)
    writer.write_agent(_pcm(200, 100, 24000), 50, turn_id=1, turn_offset_ms=0)
    summary = writer.close()
    names = sorted(p.name for p in audio_dir.iterdir())
    assert names == ["agent_0002.wav", "index.json", "user_0001.wav"]
    rate, user = _read_wav(audio_dir / "user_0001.wav")
    assert (rate, len(user), set(user.tolist())) == (16000, 1600, {100})
    rate, agent = _read_wav(audio_dir / "agent_0002.wav")
    assert (rate, len(agent)) == (24000, 2400)
    assert (audio_dir / "user_0001.wav").stat().st_mode & 0o777 == 0o600
    index = read_index(audio_dir)
    assert [
        (s["segment"], s["stream"], s["rate"], s["start_session_ms"], s["samples"], s["closed"])
        for s in index["segments"]
    ] == [
        (1, "user", 16000, 0, 1600, True),
        (2, "agent", 24000, 50, 2400, True),
    ]
    assert summary["recorded"] is True
    assert summary["duration_ms"] == 150
    assert summary["bytes"] == 44 + 3200 + 44 + 4800


def test_rotation_on_pause_resume_and_on_gap_starts_new_segments(tmp_path):
    writer, audio_dir, _ = _writer(tmp_path)
    writer.write_user(_pcm(1, 100, 16000), 1000)
    writer.write_user(_pcm(1, 100, 16000), 1100)
    writer.rotate()
    writer.write_user(_pcm(2, 100, 16000), 5000)
    writer.write_user(_pcm(3, 100, 16000), 5600)
    writer.close()
    segments = read_index(audio_dir)["segments"]
    assert [(s["segment"], s["start_session_ms"], s["samples"]) for s in segments] == [
        (1, 1000, 3200),
        (2, 5000, 1600),
        (3, 5600, 1600),
    ]
    assert all(s["closed"] for s in segments)


def test_agent_segments_per_turn_clamp_to_playing_audio_and_reset_after_stop(tmp_path):
    writer, audio_dir, _ = _writer(tmp_path)
    writer.write_agent(_pcm(1, 1000, 24000), 1000, turn_id=1, turn_offset_ms=0)
    writer.write_agent(_pcm(2, 500, 24000), 1500, turn_id=2, turn_offset_ms=0)
    writer.note_agent_stop()
    writer.write_agent(_pcm(3, 500, 24000), 2100, turn_id=3, turn_offset_ms=0)
    writer.close()
    starts = [s["start_session_ms"] for s in read_index(audio_dir)["segments"]]
    assert starts == [1000, 2000, 2100]
    assert writer.turn_span(2) == (2000, 2500)


def test_interrupted_turn_is_clipped_to_played_ms_in_index_and_timeline(tmp_path):
    writer, audio_dir, _ = _writer(tmp_path)
    writer.write_agent(_pcm(7, 2000, 24000), 1000, turn_id=4, turn_offset_ms=0)
    writer.note_agent_stop()
    writer.mark_played(4, 500)
    assert writer.turn_span(4) == (1000, 1500)
    writer.close()
    segment = read_index(audio_dir)["segments"][0]
    assert (segment["played_ms"], segment["clip_samples"]) == (500, 12000)
    timeline = plan_timeline(audio_dir)
    assert timeline.duration_ms == 1500


def test_transcript_time_maps_to_sample_offset_in_the_right_stream(tmp_path):
    writer, audio_dir, _ = _writer(tmp_path)
    writer.write_user(_pcm(1000, 1000, 16000), 2000)
    user_end = writer.user_end_ms()
    writer.write_agent(_pcm(3000, 1000, 24000), 5000, turn_id=9, turn_offset_ms=0)
    span = writer.turn_span(9)
    writer.close()
    assert user_end == 3000
    assert span is not None and span == (5000, 6000)
    timeline = plan_timeline(audio_dir)
    pcm = np.frombuffer(b"".join(render_pcm(timeline, 0, timeline.total_frames)), dtype="<i2")
    stereo = pcm.reshape(-1, 2)
    assert stereo.shape[0] == 6000 * 24
    user_col, agent_col = stereo[:, 0], stereo[:, 1]
    assert not user_col[: 2000 * 24 - 2].any()
    assert (user_col[2000 * 24 + 2 : 3000 * 24 - 2] == 1000).all()
    assert not user_col[3000 * 24 + 2 :].any()
    assert not agent_col[: 5000 * 24 - 1].any()
    assert (agent_col[5000 * 24 : 6000 * 24] == 3000).all()
    index = read_index(audio_dir)
    assert index is not None
    segment = next(s for s in index["segments"] if s["stream"] == "agent")
    offset_samples = (span[0] - segment["start_session_ms"]) * segment["rate"] // 1000
    assert offset_samples == 0


def test_user_16k_is_resampled_to_24k_with_correct_length(tmp_path):
    writer, audio_dir, _ = _writer(tmp_path)
    ramp = np.arange(0, 3200, dtype="<i2")
    writer.write_user(ramp.tobytes(), 0)
    writer.close()
    timeline = plan_timeline(audio_dir)
    assert timeline.total_frames == 3200 * 3 // 2
    left = np.frombuffer(b"".join(render_pcm(timeline, 0, timeline.total_frames)), "<i2")[0::2]
    assert abs(int(left[3]) - 2) <= 1
    assert abs(int(left[3000]) - 2000) <= 1


def test_low_disk_refuses_to_record_and_warns_once(tmp_path):
    warnings: list[dict] = []
    writer = SessionAudioWriter(
        tmp_path / "audio", warn=warnings.append, min_free_bytes=2 * 1024**3, disk_free=lambda p: 5
    )
    assert writer.start() is False
    writer.write_user(_pcm(1, 100, 16000), 0)
    summary = writer.close()
    assert warnings == []
    assert writer.refusal is not None and writer.refusal["code"] == "audio_disabled"
    assert summary["recorded"] is False
    assert not (tmp_path / "audio").exists()


def test_disk_error_warns_once_stops_writing_and_never_raises(tmp_path, monkeypatch):
    writer, audio_dir, warnings = _writer(tmp_path)
    writer.write_user(_pcm(1, 100, 16000), 0)
    writer.close()
    writer, audio_dir, warnings = _writer(tmp_path / "second")

    def boom(fd, data):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(session_audio.os, "write", boom)
    for step in range(5):
        writer.write_user(_pcm(1, 20, 16000), step * 20)
    deadline = time.monotonic() + 3
    while not writer.failed and time.monotonic() < deadline:
        time.sleep(0.01)
    assert writer.failed
    writer.write_user(_pcm(1, 20, 16000), 200)
    writer.close()
    assert [w["code"] for w in warnings] == ["audio_save_failed"]


def test_backpressure_drops_chunks_warns_once_without_blocking_producer(tmp_path, monkeypatch):
    gate = threading.Event()
    real_write = session_audio.os.write

    def slow_write(fd, data):
        gate.wait(5)
        return real_write(fd, data)

    monkeypatch.setattr(session_audio.os, "write", slow_write)
    writer, audio_dir, warnings = _writer(tmp_path, queue_max=8)
    started = time.monotonic()
    for step in range(200):
        writer.write_user(_pcm(1, 20, 16000), step * 20)
    elapsed = time.monotonic() - started
    assert elapsed < 1.0
    assert writer.dropped_chunks > 0
    assert [w["code"] for w in warnings] == ["audio_save_failed"]
    gate.set()
    writer.close()
    assert read_index(audio_dir)["segments"]


def test_recovery_repairs_truncated_short_missing_and_orphan_files(tmp_path):
    writer, audio_dir, _ = _writer(tmp_path)
    writer.write_user(_pcm(5, 200, 16000), 0)
    writer.rotate()
    writer.write_user(_pcm(6, 200, 16000), 1000)
    writer.rotate()
    writer.write_user(_pcm(7, 200, 16000), 2000)
    writer.rotate()
    writer.write_agent(_pcm(8, 200, 24000), 3000, turn_id=1, turn_offset_ms=0)
    writer.close()
    first, second, third = (audio_dir / f"user_000{n}.wav" for n in (1, 2, 3))
    with first.open("r+b") as fh:
        fh.truncate(44 + 3001)
    with second.open("r+b") as fh:
        fh.truncate(20)
    third.unlink()
    (audio_dir / "user_0099.wav").write_bytes(b"x" * 100)
    summary = recover_audio_dir(audio_dir)
    assert summary is not None and summary["has_wavs"] is True
    assert not second.exists()
    assert not (audio_dir / "user_0099.wav").exists()
    rate, samples = _read_wav(first)
    assert (rate, len(samples)) == (16000, 1500)
    segments = read_index(audio_dir)["segments"]
    assert [(s["segment"], s["samples"], s["closed"]) for s in segments] == [
        (1, 1500, True),
        (4, 4800, True),
    ]


def test_recovery_after_compression_removes_leftover_wavs_and_keeps_index(tmp_path):
    writer, audio_dir, _ = _writer(tmp_path)
    writer.write_user(_pcm(5, 200, 16000), 0)
    writer.close()
    index = read_index(audio_dir)
    index["compressed"] = True
    write_index(audio_dir, index)
    (audio_dir / OPUS_NAME).write_bytes(b"OggS")
    (audio_dir / "conversation.opus.tmp").write_bytes(b"x")
    summary = recover_audio_dir(audio_dir)
    assert summary is not None and summary["has_wavs"] is False
    assert sorted(p.name for p in audio_dir.iterdir()) == ["conversation.opus", "index.json"]
    assert len(read_index(audio_dir)["segments"]) == 1

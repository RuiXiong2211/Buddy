import wave

import numpy as np
import pytest

from bench.echo_make_monologue import (
    TEXT_PATH,
    assemble,
    duration_warning,
    preflight,
    split_paragraphs,
    write_wav,
)

pytestmark = pytest.mark.unit


def test_split_paragraphs_collapses_whitespace_and_skips_blanks():
    text = "First line\ncontinues here.\n\n\n\nSecond   paragraph.\n\n"
    assert split_paragraphs(text) == ["First line continues here.", "Second paragraph."]


def test_assemble_inserts_gaps_between_but_not_after():
    a = np.ones(10, dtype=np.float32)
    out = assemble([a, a, a], gap_ms=500, sample_rate=1000)
    assert len(out) == 3 * 10 + 2 * 500
    assert out[:10].min() == 1.0
    assert out[10:510].max() == 0.0


def test_assemble_empty_is_empty():
    assert len(assemble([], 500, 24000)) == 0


def test_write_wav_roundtrip_clips(tmp_path):
    path = tmp_path / "m.wav"
    write_wav(path, np.array([0.0, 0.5, 2.0, -2.0], dtype=np.float32), 24000)
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (1, 2, 24000)
        pcm = np.frombuffer(wav.readframes(4), dtype=np.int16)
    assert list(pcm) == [0, 16383, 32767, -32767]


def test_duration_warning_bounds():
    assert duration_warning(600) is None
    assert "outside" in str(duration_warning(300))
    assert "outside" in str(duration_warning(900))


def test_preflight_missing_text(tmp_path):
    assert "Missing text" in str(preflight("x", tmp_path / "nope.txt"))


def test_shipped_text_is_ten_minutes_of_speech():
    words = len(TEXT_PATH.read_text().split())
    assert 1500 <= words <= 1900

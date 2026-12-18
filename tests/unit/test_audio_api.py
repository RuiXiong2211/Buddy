import io
import wave
from pathlib import Path

import numpy as np
import pytest
from starlette.testclient import TestClient

from voice_agent.audio.compress import AudioCompressor
from voice_agent.audio.layout import OPUS_NAME, read_index, write_index
from voice_agent.audio.session_audio import SessionAudioWriter
from voice_agent.http.app import create_app
from voice_agent.storage import SCHEMA_VERSION, SessionStore

pytestmark = pytest.mark.unit

BASE_URL = "http://127.0.0.1:8765"
SID = "20261210T100000Z-abc123"
OTHER = "20261210T110000Z-zzz999"
FAKE_OPUS = bytes(range(256)) * 4


def _seed(store: SessionStore, sid: str = SID) -> Path:
    store.save_session(
        {
            "schema_version": SCHEMA_VERSION,
            "id": sid,
            "mode": "system_design",
            "title": "t",
            "topic": "t",
            "started_at": "2026-12-10T10:00:00Z",
            "ended_at": "2026-12-10T10:05:00Z",
            "active_duration_ms": 2500,
            "status": "ended",
            "turns": 0,
            "transcript": [],
            "audio": {
                "recorded": True,
                "duration_ms": 2000,
                "bytes": 1,
                "compression": {"status": "pending"},
            },
        }
    )
    return store.sessions_dir / sid / "audio"


def _record_wavs(audio_dir: Path) -> None:
    writer = SessionAudioWriter(audio_dir, min_free_bytes=0)
    assert writer.start()
    t16 = np.arange(16000) / 16000
    t24 = np.arange(24000) / 24000
    writer.write_user((np.sin(t16 * 2 * np.pi * 300) * 5000).astype("<i2").tobytes(), 0)
    writer.write_agent((np.sin(t24 * 2 * np.pi * 500) * 5000).astype("<i2").tobytes(), 1000, 1, 0)
    writer.close()


def _make_opus(audio_dir: Path) -> None:
    audio_dir.mkdir(parents=True, exist_ok=True)
    (audio_dir / OPUS_NAME).write_bytes(FAKE_OPUS)
    index = read_index(audio_dir)
    index["compressed"] = True
    write_index(audio_dir, index)


@pytest.fixture
def served(tmp_path):
    store = SessionStore(tmp_path)
    audio_dir = _seed(store)
    compressor = AudioCompressor(store=store, has_live_session=lambda: True, tools=None)
    live: list[str | None] = [None]
    app = create_app(
        session_token="tok",
        session_store=store,
        audio_compressor=compressor,
        ws_manager=None,
    )
    app.state.live = live
    client = TestClient(app, base_url=BASE_URL, cookies={"va_session": "tok"})
    return client, store, audio_dir


def test_opus_full_and_range_matrix(served):
    client, _, audio_dir = served
    _make_opus(audio_dir)
    url = f"/api/sessions/{SID}/audio"
    full = client.get(url)
    assert full.status_code == 200
    assert full.headers["content-type"] == "audio/ogg; codecs=opus"
    assert full.headers["accept-ranges"] == "bytes"
    assert full.headers["content-length"] == str(len(FAKE_OPUS))
    assert full.content == FAKE_OPUS

    cases = {
        "bytes=0-99": (0, 99),
        "bytes=-100": (len(FAKE_OPUS) - 100, len(FAKE_OPUS) - 1),
        "bytes=950-": (950, len(FAKE_OPUS) - 1),
        "bytes=1000-99999": (1000, len(FAKE_OPUS) - 1),
        "bytes=5-5": (5, 5),
        "bytes=-99999": (0, len(FAKE_OPUS) - 1),
    }
    for header, (first, last) in cases.items():
        resp = client.get(url, headers={"Range": header})
        assert resp.status_code == 206, header
        assert resp.headers["content-range"] == f"bytes {first}-{last}/{len(FAKE_OPUS)}"
        assert resp.headers["content-length"] == str(last - first + 1)
        assert resp.content == FAKE_OPUS[first : last + 1]

    for header in ("bytes=2000-", "bytes=1024-", "bytes=5-2", "bytes=-0", "bytes=-", "bytes=a-b"):
        resp = client.get(url, headers={"Range": header})
        assert resp.status_code == 416, header
        assert resp.headers["content-range"] == f"bytes */{len(FAKE_OPUS)}"

    multi = client.get(url, headers={"Range": "bytes=0-1,5-6"})
    assert multi.status_code == 416
    other_unit = client.get(url, headers={"Range": "items=0-1"})
    assert other_unit.status_code == 200 and other_unit.content == FAKE_OPUS


def test_wav_mix_fallback_is_a_valid_stereo_wav_and_ranges_match_the_full_body(served):
    client, _, audio_dir = served
    _record_wavs(audio_dir)
    url = f"/api/sessions/{SID}/audio"
    full = client.get(url)
    assert full.status_code == 200
    assert full.headers["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(full.content), "rb") as fh:
        assert (fh.getnchannels(), fh.getframerate(), fh.getnframes()) == (2, 24000, 48000)
        frames = np.frombuffer(fh.readframes(fh.getnframes()), dtype="<i2").reshape(-1, 2)
    assert frames[:24000, 1].any() is np.False_ and frames[:24000, 0].any()
    assert frames[24000:, 1].any() and not frames[24000:, 0].any()
    assert int(full.headers["content-length"]) == len(full.content) == 44 + 48000 * 4
    for header in ("bytes=0-43", "bytes=44-", "bytes=-1000", "bytes=1-2", "bytes=50001-60003"):
        resp = client.get(url, headers={"Range": header})
        assert resp.status_code == 206
        first, _, last = header.removeprefix("bytes=").partition("-")
        size = len(full.content)
        if not first:
            lo, hi = size - int(last), size - 1
        else:
            lo, hi = int(first), min(int(last) if last else size - 1, size - 1)
        assert resp.content == full.content[lo : hi + 1], header
    assert client.get(url, headers={"Range": f"bytes={len(full.content)}-"}).status_code == 416
    assert client.get(url + "?format=wav").headers["content-type"] == "audio/wav"
    assert client.get(url + "?format=opus").status_code == 404


def test_opus_is_preferred_and_wav_format_unavailable_after_compression(served):
    client, _, audio_dir = served
    _make_opus(audio_dir)
    url = f"/api/sessions/{SID}/audio"
    assert client.get(url + "?format=opus").content == FAKE_OPUS
    assert client.get(url + "?format=wav").status_code == 404
    assert client.get(url + "?format=mp3").status_code == 400


def test_404_when_nothing_recorded_and_for_unknown_or_invalid_ids(served):
    client, store, _ = served
    assert client.get(f"/api/sessions/{SID}/audio").status_code == 404
    assert client.get(f"/api/sessions/{OTHER}/audio").status_code == 404
    assert client.get("/api/sessions/not-an-id/audio").status_code == 400
    assert client.get("/api/sessions/..%2f..%2fetc/audio").status_code in (400, 404)
    (store.sessions_dir / "audio").mkdir()
    assert client.get("/api/sessions/%2e%2e/audio").status_code in (400, 404)


def test_audio_requires_cookie_and_allowed_origin_and_host(served):
    _, store, audio_dir = served
    _make_opus(audio_dir)
    app = create_app(session_token="tok", session_store=store)
    url = f"/api/sessions/{SID}/audio"
    bare = TestClient(app, base_url=BASE_URL)
    assert bare.get(url).status_code == 403
    assert bare.get(url, headers={"Origin": BASE_URL}).status_code == 403
    assert bare.get(url, headers={"Sec-Fetch-Site": "same-origin"}).status_code == 403
    assert bare.post(url + "/recompress", headers={"Origin": BASE_URL}).status_code == 403
    cookie = {"Cookie": "va_session=tok"}
    assert bare.get(url, headers={**cookie, "Origin": "http://evil.example"}).status_code == 403
    assert bare.get(url, headers={**cookie, "Host": "evil.example"}).status_code == 403
    assert bare.get(url, headers=cookie).status_code == 200


def test_session_detail_exposes_audio_block_with_available_formats(served):
    client, _, audio_dir = served
    _record_wavs(audio_dir)
    audio = client.get(f"/api/sessions/{SID}").json()["audio"]
    assert audio["recorded"] is True
    assert audio["compression"] == {"status": "pending"}
    assert audio["formats"] == ["wav"]
    _make_opus(audio_dir)
    for path in audio_dir.glob("*.wav"):
        path.unlink()
    assert client.get(f"/api/sessions/{SID}").json()["audio"]["formats"] == ["opus"]


def test_session_without_audio_block_reports_not_recorded(served):
    client, store, _ = served
    record = store.get_session(SID)
    assert record is not None
    raw = {k: v for k, v in record.items() if k not in ("audio", "notes", "diagram")}
    raw.pop("has_diagram_png", None)
    store.save_session(raw)
    audio = client.get(f"/api/sessions/{SID}").json()["audio"]
    assert audio == {
        "recorded": False,
        "duration_ms": 0,
        "compression": {"status": "none"},
        "bytes": 0,
        "formats": [],
    }


def test_delete_removes_the_audio_directory(served):
    client, store, audio_dir = served
    _record_wavs(audio_dir)
    assert audio_dir.is_dir()
    assert client.delete(f"/api/sessions/{SID}", headers={"Origin": BASE_URL}).status_code == 204
    assert not (store.sessions_dir / SID).exists()


def test_recompress_endpoint_rules(served):
    client, store, audio_dir = served
    url = f"/api/sessions/{SID}/audio/recompress"
    headers = {"Origin": BASE_URL}
    assert client.post(url, headers=headers).status_code == 409
    assert (
        client.post(f"/api/sessions/{OTHER}/audio/recompress", headers=headers).status_code == 404
    )
    _record_wavs(audio_dir)
    resp = client.post(url, headers=headers)
    assert resp.status_code == 200 and resp.json() == {"status": "pending"}
    assert client.post(url, headers=headers).status_code == 409

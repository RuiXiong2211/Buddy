import http.client
import json
import threading
import wave

import pytest

from bench.echo_server import EchoServer, host_allowed, origin_allowed, parse_meta, wav_problem

pytestmark = pytest.mark.unit

META = {"sample_rate": 48000, "playback_offset_ms": 512.5, "playback_duration_ms": 1000}


def write_wav(path, frames=100, channels=1, width=2):
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(width)
        wav.setframerate(16000)
        wav.writeframes(b"\x00" * frames * channels * width)


def test_host_allowed_only_loopback_with_port():
    assert host_allowed("127.0.0.1:8790", 8790)
    assert host_allowed("localhost:8790", 8790)
    assert not host_allowed("127.0.0.1:9999", 8790)
    assert not host_allowed("evil.example:8790", 8790)
    assert not host_allowed("127.0.0.1", 8790)
    assert not host_allowed(None, 8790)


def test_origin_allowed_requires_exact_loopback_origin():
    assert origin_allowed("http://127.0.0.1:8790", 8790)
    assert origin_allowed("http://localhost:8790", 8790)
    assert not origin_allowed("http://evil.example", 8790)
    assert not origin_allowed("https://127.0.0.1:8790", 8790)
    assert not origin_allowed("http://127.0.0.1:1", 8790)
    assert not origin_allowed(None, 8790)


def test_parse_meta_accepts_complete_numeric_meta():
    assert parse_meta(json.dumps(META)) == META


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "not json",
        "[1]",
        json.dumps({"sample_rate": 1}),
        json.dumps({**META, "sample_rate": "48000"}),
    ],
)
def test_parse_meta_rejects_bad_input(header):
    assert parse_meta(header) is None


def test_wav_problem_accepts_mono_16bit(tmp_path):
    write_wav(tmp_path / "ok.wav")
    assert wav_problem(tmp_path / "ok.wav") is None


def test_wav_problem_rejects_bad_files(tmp_path):
    write_wav(tmp_path / "stereo.wav", channels=2)
    write_wav(tmp_path / "empty.wav", frames=0)
    (tmp_path / "junk.wav").write_bytes(b"not a wav at all")
    assert "mono" in str(wav_problem(tmp_path / "stereo.wav"))
    assert "empty" in str(wav_problem(tmp_path / "empty.wav"))
    assert "valid" in str(wav_problem(tmp_path / "junk.wav"))


@pytest.fixture
def server(tmp_path):
    web = tmp_path / "web"
    (web / "bench").mkdir(parents=True)
    (web / "bench" / "echo.html").write_text("<html>echo</html>")
    playback = tmp_path / "playback.wav"
    write_wav(playback)
    results = tmp_path / "results"
    results.mkdir()
    srv = EchoServer(0, web, playback, results)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def request(server, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)
    conn.request(method, path, body=body, headers=headers or {})
    response = conn.getresponse()
    data = response.read()
    conn.close()
    return response.status, data


def wav_bytes(tmp_path):
    path = tmp_path / "up.wav"
    write_wav(path)
    return path.read_bytes()


def test_get_serves_page_and_rejects_foreign_host(server):
    status, body = request(server, "GET", "/bench/echo.html")
    assert (status, body) == (200, b"<html>echo</html>")
    status, _ = request(server, "GET", "/bench/echo.html", headers={"Host": "evil.example"})
    assert status == 403


def test_get_unknown_path_is_404(server):
    assert request(server, "GET", "/etc/passwd")[0] == 404


def test_upload_saves_wav_and_meta(server, tmp_path):
    origin = f"http://127.0.0.1:{server.server_port}"
    headers = {"Origin": origin, "X-Echo-Meta": json.dumps(META)}
    status, body = request(server, "POST", "/upload", wav_bytes(tmp_path), headers)
    assert status == 200
    saved = json.loads(body)["saved"]
    assert wav_problem(server.results_dir / saved.rsplit("/", 1)[1]) is None
    sidecars = list(server.results_dir.glob("*.json"))
    assert json.loads(sidecars[0].read_text()) == META


def test_upload_rejects_missing_or_foreign_origin(server, tmp_path):
    headers = {"X-Echo-Meta": json.dumps(META)}
    assert request(server, "POST", "/upload", wav_bytes(tmp_path), headers)[0] == 403
    headers["Origin"] = "http://evil.example"
    assert request(server, "POST", "/upload", wav_bytes(tmp_path), headers)[0] == 403
    assert list(server.results_dir.iterdir()) == []


def test_upload_rejects_bad_meta_and_bad_wav(server):
    origin = f"http://127.0.0.1:{server.server_port}"
    assert request(server, "POST", "/upload", b"x", {"Origin": origin})[0] == 400
    headers = {"Origin": origin, "X-Echo-Meta": json.dumps(META)}
    assert request(server, "POST", "/upload", b"not a wav", headers)[0] == 400
    assert list(server.results_dir.iterdir()) == []

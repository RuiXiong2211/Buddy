import argparse
import json
import sys
import time
import wave
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "web"
PLAYBACK_PATH = ROOT / "bench" / "fixtures" / "echo-monologue.wav"
RESULTS_DIR = ROOT / "bench" / "results"
DEFAULT_PORT = 8790
MAX_UPLOAD_BYTES = 256 * 1024 * 1024
META_KEYS = ("sample_rate", "playback_offset_ms", "playback_duration_ms")

STATIC = {
    "/": ("bench/echo.html", "text/html; charset=utf-8"),
    "/bench/echo.html": ("bench/echo.html", "text/html; charset=utf-8"),
    "/bench/echo.js": ("bench/echo.js", "text/javascript; charset=utf-8"),
    "/bench/echo_wav.js": ("bench/echo_wav.js", "text/javascript; charset=utf-8"),
    "/bench/echo_worklet.js": ("bench/echo_worklet.js", "text/javascript; charset=utf-8"),
}


def host_allowed(host: str | None, port: int) -> bool:
    return host in {f"127.0.0.1:{port}", f"localhost:{port}"}


def origin_allowed(origin: str | None, port: int) -> bool:
    return origin in {f"http://127.0.0.1:{port}", f"http://localhost:{port}"}


def parse_meta(header: str | None) -> dict | None:
    if not header:
        return None
    try:
        meta = json.loads(header)
    except json.JSONDecodeError:
        return None
    if not isinstance(meta, dict):
        return None
    for key in META_KEYS:
        value = meta.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            return None
    return meta


def wav_problem(path: Path) -> str | None:
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                return "expected mono 16-bit PCM WAV"
            if wav.getnframes() == 0:
                return "empty recording"
    except (wave.Error, EOFError) as exc:
        return f"not a valid WAV: {exc}"
    return None


class EchoHandler(BaseHTTPRequestHandler):
    server: "EchoServer"

    def _reply(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        self._reply(status, json.dumps(payload).encode(), "application/json")

    def _allowed(self, require_origin: bool) -> bool:
        port = self.server.server_port
        if not host_allowed(self.headers.get("Host"), port):
            return False
        origin = self.headers.get("Origin")
        if origin is None:
            return not require_origin
        return origin_allowed(origin, port)

    def do_GET(self) -> None:
        if not self._allowed(require_origin=False):
            return self._json(403, {"error": "forbidden"})
        path = self.path.split("?", 1)[0]
        if path == "/echo-monologue.wav":
            return self._serve_file(self.server.playback_path, "audio/wav")
        if path == "/lib/pcm.js":
            return self._serve_file(self.server.web_dir / "lib" / "pcm.js", "text/javascript")
        if path in STATIC:
            name, content_type = STATIC[path]
            return self._serve_file(self.server.web_dir / name, content_type)
        self._json(404, {"error": "not found"})

    def _serve_file(self, path: Path, content_type: str) -> None:
        if not path.is_file():
            return self._json(404, {"error": f"missing {path.name}"})
        self._reply(200, path.read_bytes(), content_type)

    def do_POST(self) -> None:
        if not self._allowed(require_origin=True):
            return self._json(403, {"error": "forbidden"})
        if self.path.split("?", 1)[0] != "/upload":
            return self._json(404, {"error": "not found"})
        meta = parse_meta(self.headers.get("X-Echo-Meta"))
        if meta is None:
            return self._json(400, {"error": "bad or missing X-Echo-Meta"})
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_UPLOAD_BYTES:
            return self._json(413, {"error": "bad upload size"})
        self._save(self.rfile.read(length), meta)

    def _save(self, body: bytes, meta: dict) -> None:
        stem = f"echo-recording-{time.strftime('%Y%m%dT%H%M%S%z')}"
        wav_path = self.server.results_dir / f"{stem}.wav"
        wav_path.write_bytes(body)
        problem = wav_problem(wav_path)
        if problem:
            wav_path.unlink()
            return self._json(400, {"error": problem})
        wav_path.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"saved {wav_path}")
        print(f"analyze: scripts/bench.sh echo_analyze --recording {wav_path}")
        self._json(200, {"saved": str(wav_path)})


class EchoServer(HTTPServer):
    def __init__(self, port: int, web_dir: Path, playback_path: Path, results_dir: Path):
        super().__init__(("127.0.0.1", port), EchoHandler)
        self.web_dir = web_dir
        self.playback_path = playback_path
        self.results_dir = results_dir


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Serve the echo capture page on 127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    if not PLAYBACK_PATH.is_file():
        print(
            f"Missing {PLAYBACK_PATH}. Generate it with scripts/bench.sh echo_make_monologue.",
            file=sys.stderr,
        )
        return 2
    server = EchoServer(args.port, WEB_DIR, PLAYBACK_PATH, RESULTS_DIR)
    print(f"Open in Chrome: http://127.0.0.1:{server.server_port}/bench/echo.html")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

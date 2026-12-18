import asyncio
import contextlib
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = (SAMPLE_RATE * FRAME_MS) // 1000
FRAME_BYTES = FRAME_SAMPLES * 2


@dataclass(slots=True)
class HarnessConfig:
    mode: str = "system_design"
    headphones: bool = False
    topic: str | None = None
    pace: float = 1.0
    trailing_silence_ms: int = 800
    inject_barge_in: bool = False
    inject_pause_resume: bool = False
    expect_llm_stall: bool = False
    turn_wait_timeout_s: float = 15.0
    output_jsonl: Path | None = None


@dataclass(slots=True)
class HarnessResult:
    session_id: str
    events: list[dict[str, Any]] = field(default_factory=list)
    audio_down_frames: int = 0
    audio_down_ms: int = 0
    turns_acked: int = 0
    tts_stops: int = 0
    turn_latencies: list[dict[str, Any]] = field(default_factory=list)


def load_wav_16k_pcm(path: Path, *, max_seconds: float | None = None) -> bytes:
    with wave.open(str(path), "rb") as wav:
        if wav.getsampwidth() != 2:
            raise ValueError(f"{path}: expected 16-bit PCM WAV")
        rate = wav.getframerate()
        channels = wav.getnchannels()
        nframes = wav.getnframes()
        if max_seconds is not None:
            nframes = min(nframes, int(rate * max_seconds))
        pcm = np.frombuffer(wav.readframes(nframes), dtype="<i2")
    if channels > 1:
        audio = pcm.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768.0
    elif rate != SAMPLE_RATE:
        audio = pcm.astype(np.float32) / 32768.0
    else:
        return pcm.tobytes()
    if rate != SAMPLE_RATE:
        import soxr

        audio = soxr.resample(audio, rate, SAMPLE_RATE)
    clipped = np.clip(audio, -1.0, 1.0)
    return np.rint(clipped * 32767.0).astype("<i2").tobytes()


def slice_20ms_frames(pcm_16k: bytes, *, trailing_silence_ms: int = 800) -> list[bytes]:
    frames: list[bytes] = []
    for offset in range(0, len(pcm_16k), FRAME_BYTES):
        chunk = pcm_16k[offset : offset + FRAME_BYTES]
        if len(chunk) < FRAME_BYTES:
            chunk = chunk + (b"\x00" * (FRAME_BYTES - len(chunk)))
        frames.append(chunk)
    silence_count = max(0, trailing_silence_ms // FRAME_MS)
    frames.extend(b"\x00" * FRAME_BYTES for _ in range(silence_count))
    return frames


class WsTransport(Protocol):
    async def send_text(self, text: str) -> None: ...

    async def send_bytes(self, data: bytes) -> None: ...

    async def receive(self) -> tuple[str, Any]: ...

    async def close(self) -> None: ...


class LiveWsTransport:
    def __init__(self, ws: Any) -> None:
        self._ws = ws

    async def send_text(self, text: str) -> None:
        await self._ws.send(text)

    async def send_bytes(self, data: bytes) -> None:
        await self._ws.send(data)

    async def receive(self) -> tuple[str, Any]:
        try:
            item = await self._ws.recv()
        except Exception:
            return ("close", None)
        if isinstance(item, bytes):
            return ("bytes", item)
        return ("text", str(item))

    async def close(self) -> None:
        await self._ws.close()


class InProcessWsTransport:
    def __init__(
        self,
        app: Any,
        *,
        host: str = "127.0.0.1:8765",
        path: str = "/ws",
        cookie: str | None = None,
    ) -> None:
        self._app = app
        self._host = host
        self._cookie = cookie
        self._path = path
        self._c2s: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._s2c: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._task: asyncio.Task[None] | None = None
        self._closed = False

    async def start(self) -> None:
        scope = {
            "type": "websocket",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "scheme": "ws",
            "path": self._path,
            "raw_path": self._path.encode("ascii"),
            "query_string": b"",
            "headers": [
                (b"host", self._host.encode("ascii")),
                (b"origin", f"http://{self._host}".encode("ascii")),
                *([(b"cookie", self._cookie.encode("ascii"))] if self._cookie else []),
            ],
            "subprotocols": [],
        }
        await self._c2s.put({"type": "websocket.connect"})
        self._task = asyncio.create_task(self._app(scope, self._c2s.get, self._s2c.put))
        first = await self._s2c.get()
        if first.get("type") != "websocket.accept":
            raise RuntimeError(f"websocket rejected: {first}")

    async def send_text(self, text: str) -> None:
        await self._c2s.put({"type": "websocket.receive", "text": text})

    async def send_bytes(self, data: bytes) -> None:
        await self._c2s.put({"type": "websocket.receive", "bytes": data})

    async def receive(self) -> tuple[str, Any]:
        msg = await self._s2c.get()
        msg_type = msg.get("type")
        if msg_type == "websocket.close":
            self._closed = True
            return ("close", msg.get("code"))
        if msg.get("bytes") is not None:
            return ("bytes", msg["bytes"])
        return ("text", msg.get("text", ""))

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._c2s.put({"type": "websocket.disconnect", "code": 1000})
        if self._task is not None:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._task, timeout=2.0)

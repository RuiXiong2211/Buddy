import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from voice_agent.audio.layout import MIX_RATE
from voice_agent.config.audio import COMPRESS_NICE, OPUS_BITRATE

PAUSE_POLL_S = 0.2
PROBE_TIMEOUT_S = 120


class CompressionError(Exception):
    pass


class CompressionCancelledError(Exception):
    pass


class FfmpegTools:
    def __init__(
        self,
        *,
        ffmpeg: str | None = None,
        ffprobe: str | None = None,
        nice: int = COMPRESS_NICE,
        bitrate: str = OPUS_BITRATE,
    ) -> None:
        self._ffmpeg = ffmpeg or shutil.which("ffmpeg")
        self._ffprobe = ffprobe or shutil.which("ffprobe")
        self._nice = nice
        self._bitrate = bitrate

    def prefix(self) -> list[str]:
        parts: list[str] = []
        if shutil.which("nice"):
            parts += ["nice", "-n", str(self._nice)]
        if shutil.which("taskpolicy"):
            parts += ["taskpolicy", "-b"]
        elif shutil.which("ionice"):
            parts += ["ionice", "-c", "3"]
        return parts

    def _require(self) -> tuple[str, str]:
        if not self._ffmpeg or not self._ffprobe:
            raise CompressionError("ffmpeg and ffprobe are not installed")
        return self._ffmpeg, self._ffprobe

    def encode_command(self, out: Path) -> list[str]:
        ffmpeg, _ = self._require()
        return [
            *self.prefix(),
            ffmpeg,
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "s16le",
            "-ar",
            str(MIX_RATE),
            "-ac",
            "2",
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-b:a",
            self._bitrate,
            "-vbr",
            "on",
            "-application",
            "voip",
            "-ar",
            str(MIX_RATE),
            "-f",
            "ogg",
            str(out),
        ]

    def encode(
        self,
        out: Path,
        pcm: Iterable[bytes],
        cancel: threading.Event,
        should_wait: Callable[[], bool],
    ) -> None:
        proc = subprocess.Popen(
            self.encode_command(out),
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stderr is not None
        try:
            for chunk in pcm:
                while should_wait() and not cancel.is_set():
                    time.sleep(PAUSE_POLL_S)
                if cancel.is_set():
                    raise CompressionCancelledError
                proc.stdin.write(chunk)
            proc.stdin.close()
            error = proc.stderr.read().decode("utf-8", "replace").strip()
            code = proc.wait()
        except BrokenPipeError:
            error = proc.stderr.read().decode("utf-8", "replace").strip()
            code = proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        if code != 0:
            raise CompressionError(error or f"ffmpeg exited with {code}")

    def duration_ms(self, path: Path) -> int:
        _, ffprobe = self._require()
        result = subprocess.run(
            [
                *self.prefix(),
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S,
            check=False,
        )
        try:
            return round(float(result.stdout.strip()) * 1000)
        except ValueError as exc:
            raise CompressionError(result.stderr.strip() or "ffprobe returned no duration") from exc

    def decodes(self, path: Path) -> bool:
        ffmpeg, _ = self._require()
        result = subprocess.run(
            [*self.prefix(), ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-f", "null", "-"],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_S * 10,
            check=False,
        )
        return result.returncode == 0 and not result.stderr.strip()

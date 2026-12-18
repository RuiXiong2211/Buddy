import asyncio
import re
from collections.abc import Callable, Iterator
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from voice_agent.audio.compress import AudioCompressor
from voice_agent.audio.layout import AUDIO_DIRNAME, OPUS_NAME, has_wavs
from voice_agent.audio.mix import Timeline, iter_wav_range, plan_timeline
from voice_agent.storage.sessions import SessionStore, is_valid_session_id

OPUS_MEDIA_TYPE = "audio/ogg; codecs=opus"
WAV_MEDIA_TYPE = "audio/wav"
CHUNK_BYTES = 64 * 1024
_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
FORMATS = frozenset(("auto", "opus", "wav"))


class RangeNotSatisfiableError(Exception):
    pass


def parse_range(header: str | None, size: int) -> tuple[int, int] | None:
    if header is None or not header.lower().startswith("bytes="):
        return None
    match = _RANGE_RE.fullmatch(header.strip().lower())
    if match is None:
        raise RangeNotSatisfiableError
    first, last = match.groups()
    if not first and not last:
        raise RangeNotSatisfiableError
    if not first:
        count = int(last)
        if count == 0 or size == 0:
            raise RangeNotSatisfiableError
        return max(0, size - count), size - 1
    start = int(first)
    end = size - 1 if not last else min(int(last), size - 1)
    if start >= size or end < start:
        raise RangeNotSatisfiableError
    return start, end


def _file_chunks(path: Path, start: int, end: int) -> Iterator[bytes]:
    remaining = end - start + 1
    with path.open("rb") as fh:
        fh.seek(start)
        while remaining > 0:
            data = fh.read(min(CHUNK_BYTES, remaining))
            if not data:
                return
            remaining -= len(data)
            yield data


def _ranged_response(
    request: Request,
    size: int,
    media_type: str,
    chunks: Callable[[int, int], Iterator[bytes]],
) -> Response:
    headers = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "no-cache",
        "X-Content-Type-Options": "nosniff",
    }
    try:
        span = parse_range(request.headers.get("range"), size)
    except RangeNotSatisfiableError:
        headers["Content-Range"] = f"bytes */{size}"
        return Response(status_code=416, headers=headers)
    start, end = span if span is not None else (0, size - 1)
    headers["Content-Length"] = str(max(0, end - start + 1))
    if span is not None:
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    if size == 0:
        return Response(status_code=200, media_type=media_type, headers=headers)
    return StreamingResponse(
        chunks(start, end),
        status_code=206 if span is not None else 200,
        media_type=media_type,
        headers=headers,
    )


def _wav_timeline(audio_dir: Path) -> Timeline | None:
    if not has_wavs(audio_dir):
        return None
    timeline = plan_timeline(audio_dir)
    return timeline if timeline.total_frames > 0 else None


def register_audio_routes(
    app: FastAPI,
    *,
    store: SessionStore,
    get_live_session_id: Callable[[], str | None] = lambda: None,
    compressor: AudioCompressor | None = None,
) -> None:
    def audio_dir_for(session_id: str) -> Path:
        return store.sessions_dir / session_id / AUDIO_DIRNAME

    @app.get("/api/sessions/{session_id}/audio")
    async def get_audio(session_id: str, request: Request, format: str = "auto") -> Response:
        if not is_valid_session_id(session_id) or format not in FORMATS:
            return JSONResponse({"detail": "invalid request"}, status_code=400)
        if not await asyncio.to_thread(store.session_exists, session_id):
            return JSONResponse({"detail": "session not found"}, status_code=404)
        if get_live_session_id() == session_id:
            return JSONResponse({"detail": "session is still live"}, status_code=409)
        audio_dir = audio_dir_for(session_id)
        opus = audio_dir / OPUS_NAME
        if format in ("auto", "opus") and opus.is_file():
            size = opus.stat().st_size
            return _ranged_response(
                request, size, OPUS_MEDIA_TYPE, lambda a, b: _file_chunks(opus, a, b)
            )
        timeline = None if format == "opus" else await asyncio.to_thread(_wav_timeline, audio_dir)
        if timeline is None:
            return JSONResponse({"detail": "no audio for this session"}, status_code=404)
        return _ranged_response(
            request,
            timeline.wav_size,
            WAV_MEDIA_TYPE,
            lambda a, b: iter_wav_range(timeline, a, b + 1),
        )

    @app.post("/api/sessions/{session_id}/audio/recompress")
    async def recompress(session_id: str) -> Response:
        if not is_valid_session_id(session_id):
            return JSONResponse({"detail": "invalid session id"}, status_code=400)
        if not await asyncio.to_thread(store.session_exists, session_id):
            return JSONResponse({"detail": "session not found"}, status_code=404)
        if get_live_session_id() is not None:
            return JSONResponse(
                {"code": "live_session", "detail": "Cannot recompress while a session is live."},
                status_code=409,
            )
        if await asyncio.to_thread(store.read_status, session_id) == "paused":
            return JSONResponse(
                {"code": "session_paused", "detail": "Resume or end the session first."},
                status_code=409,
            )
        if compressor is not None and compressor.is_active(session_id):
            return JSONResponse(
                {"code": "compression_in_progress", "detail": "Compression is already queued."},
                status_code=409,
            )
        if compressor is None or not await compressor.request_recompress(session_id):
            return JSONResponse(
                {"code": "no_segments", "detail": "No uncompressed audio to compress."},
                status_code=409,
            )
        return JSONResponse({"status": "pending"}, status_code=200)

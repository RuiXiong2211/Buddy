import asyncio
import json

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from voice_agent.storage.sessions import SessionStore, is_valid_session_id
from voice_agent.storage.transfer import (
    MAX_IMPORT_BODY_BYTES,
    ImportConflictError,
    ImportValidationError,
    build_export_payload,
    import_session_payload,
    iter_export_json,
)


async def _read_bounded_body(request: Request, max_bytes: int) -> bytes | None:
    raw_len = request.headers.get("content-length")
    if raw_len is not None:
        try:
            if int(raw_len) > max_bytes:
                return None
        except ValueError:
            pass
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > max_bytes:
            return None
        buf.extend(chunk)
    return bytes(buf)


def register_transfer_routes(app: FastAPI, *, store: SessionStore) -> None:
    @app.get("/api/sessions/{session_id}/export")
    async def export_session(session_id: str) -> Response:
        if not is_valid_session_id(session_id):
            return JSONResponse({"detail": "invalid session id"}, status_code=400)
        payload = await asyncio.to_thread(build_export_payload, store, session_id)
        if payload is None:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        return StreamingResponse(
            iter_export_json(payload),
            media_type="application/json",
            headers={
                "Content-Disposition": 'attachment; filename="transcript.json"',
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/sessions/import")
    async def import_session(request: Request) -> Response:
        raw_body = await _read_bounded_body(request, MAX_IMPORT_BODY_BYTES)
        if raw_body is None:
            return JSONResponse({"detail": "import payload exceeds 20 MB limit"}, status_code=413)
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return JSONResponse({"detail": "invalid JSON"}, status_code=400)
        as_copy = request.query_params.get("as_copy", "").lower() in ("1", "true", "yes")
        try:
            result = await asyncio.to_thread(import_session_payload, store, parsed, as_copy=as_copy)
        except ImportValidationError as exc:
            return JSONResponse({"code": exc.code, "detail": exc.message}, status_code=400)
        except ImportConflictError as exc:
            return JSONResponse(
                {
                    "code": "session_conflict",
                    "detail": str(exc),
                },
                status_code=409,
            )
        status_code = 201 if result.get("created") else 200
        return JSONResponse(result, status_code=status_code)

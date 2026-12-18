import asyncio
import base64
import binascii
import json
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from voice_agent.http.models_api import RESIDENCY_NOT_READY_REASONS, not_ready_payload
from voice_agent.storage.sessions import (
    MAX_DIAGRAM_PNG_BYTES,
    MAX_WORKSPACE_BODY_BYTES,
    PNG_SIGNATURE,
    VALID_MODES,
    PayloadTooLargeError,
    SessionNotFoundError,
    SessionStore,
    is_valid_session_id,
)


def _validate_id(session_id: str) -> JSONResponse | None:
    if not is_valid_session_id(session_id):
        return JSONResponse({"detail": "invalid session id"}, status_code=400)
    return None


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


def _decode_diagram_png(raw: Any) -> tuple[bytes | None, JSONResponse | None]:
    if raw is None:
        return None, None
    if not isinstance(raw, str):
        return None, JSONResponse(
            {"detail": "diagram_png must be a base64 string"}, status_code=400
        )
    if not raw or raw.startswith("data:") or "," in raw:
        return None, JSONResponse(
            {"detail": "diagram_png must be base64 without data-URL prefix"}, status_code=400
        )
    try:
        decoded = base64.b64decode(raw, validate=True)
    except (ValueError, binascii.Error):
        return None, JSONResponse({"detail": "invalid base64 in diagram_png"}, status_code=400)
    if len(decoded) > MAX_DIAGRAM_PNG_BYTES:
        return None, JSONResponse({"detail": "diagram_png exceeds 6 MB limit"}, status_code=413)
    if not decoded.startswith(PNG_SIGNATURE):
        return None, JSONResponse({"detail": "diagram_png is not a valid PNG"}, status_code=400)
    return decoded, None


def _parse_workspace_payload(
    raw_body: bytes,
) -> tuple[tuple[str, dict[str, Any] | None, bytes | None] | None, JSONResponse | None]:
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, JSONResponse({"detail": "invalid JSON"}, status_code=400)
    if not isinstance(payload, dict):
        return None, JSONResponse({"detail": "body must be a JSON object"}, status_code=400)
    notes = payload.get("notes")
    if not isinstance(notes, str):
        return None, JSONResponse({"detail": "notes must be a string"}, status_code=400)
    diagram = payload.get("diagram")
    if diagram is not None and not isinstance(diagram, dict):
        return None, JSONResponse({"detail": "diagram must be an object or null"}, status_code=400)
    png_bytes, png_err = _decode_diagram_png(payload.get("diagram_png"))
    if png_err is not None:
        return None, png_err
    return (notes, diagram, png_bytes), None


def register_sessions_routes(
    app: FastAPI,
    *,
    store: SessionStore,
    get_live_session_id: Callable[[], str | None] = lambda: None,
    release_detached_session: Callable[[str], Awaitable[bool]] | None = None,
    analysis_coordinator: Any | None = None,
    audio_compressor: Any | None = None,
    get_ready_reason: Callable[[], str | None] = lambda: None,
) -> None:
    @app.get("/api/sessions")
    async def list_sessions(mode: str | None = None) -> Response:
        if mode is not None and mode not in VALID_MODES:
            return JSONResponse({"detail": "invalid mode"}, status_code=400)
        items = await asyncio.to_thread(store.list_sessions, mode=mode)
        return JSONResponse(items)

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> Response:
        if (err := _validate_id(session_id)) is not None:
            return err
        record = await asyncio.to_thread(store.get_session, session_id)
        if record is None:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        return JSONResponse(record)

    @app.delete("/api/sessions/{session_id}")
    async def delete_session(session_id: str) -> Response:
        if (err := _validate_id(session_id)) is not None:
            return err
        if release_detached_session is not None:
            if not await release_detached_session(session_id):
                return JSONResponse({"detail": "cannot delete live session"}, status_code=409)
        elif get_live_session_id() == session_id:
            return JSONResponse({"detail": "cannot delete live session"}, status_code=409)
        if audio_compressor is not None:
            await audio_compressor.cancel_session(session_id)
        deleted = await asyncio.to_thread(store.delete_session, session_id)
        if not deleted:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        if analysis_coordinator is not None:
            analysis_coordinator.on_session_deleted(session_id)
        return Response(status_code=204)

    @app.put("/api/sessions/{session_id}/workspace")
    async def put_workspace(session_id: str, request: Request) -> Response:
        if (err := _validate_id(session_id)) is not None:
            return err
        raw_body = await _read_bounded_body(request, MAX_WORKSPACE_BODY_BYTES)
        if raw_body is None:
            return JSONResponse({"detail": "workspace payload exceeds 8 MB limit"}, status_code=413)
        parsed, parse_err = _parse_workspace_payload(raw_body)
        if parse_err is not None or parsed is None:
            return parse_err or JSONResponse({"detail": "invalid workspace"}, status_code=400)
        notes, diagram, png_bytes = parsed
        try:
            await asyncio.to_thread(
                store.save_workspace,
                session_id,
                notes=notes,
                diagram=diagram,
                diagram_png=png_bytes,
            )
        except SessionNotFoundError:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        except PayloadTooLargeError:
            return JSONResponse({"detail": "diagram_png exceeds 6 MB limit"}, status_code=413)
        return Response(status_code=204)

    @app.get("/api/sessions/{session_id}/diagram.png")
    async def get_diagram_png(session_id: str) -> Response:
        if (err := _validate_id(session_id)) is not None:
            return err
        png = await asyncio.to_thread(store.get_diagram_png, session_id)
        if png is None:
            return JSONResponse({"detail": "diagram png not found"}, status_code=404)
        return Response(content=png, media_type="image/png")

    @app.post("/api/sessions/{session_id}/diagram-analysis/retry")
    async def retry_diagram_analysis(session_id: str) -> Response:
        if (err := _validate_id(session_id)) is not None:
            return err
        record = await asyncio.to_thread(store.get_session, session_id)
        if record is None:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        has_png = await asyncio.to_thread(store.has_diagram_png, session_id)
        if not has_png:
            return JSONResponse({"detail": "diagram png not found"}, status_code=404)
        ready_reason = get_ready_reason()
        if ready_reason in RESIDENCY_NOT_READY_REASONS:
            return JSONResponse(not_ready_payload(ready_reason), status_code=503)
        if get_live_session_id() is not None:
            return JSONResponse(
                {
                    "code": "live_session",
                    "detail": "Cannot retry diagram analysis while a live session is active.",
                },
                status_code=409,
            )
        analysis = record.get("diagram_analysis")
        status = analysis.get("status") if isinstance(analysis, dict) else "none"
        if status in ("pending", "running") or (
            analysis_coordinator is not None
            and analysis_coordinator.is_session_active(session_id, kind="diagram")
        ):
            return JSONResponse(
                {
                    "code": "analysis_in_progress",
                    "detail": "Diagram analysis is already pending or running.",
                },
                status_code=409,
            )
        if analysis_coordinator is not None:
            await analysis_coordinator.enqueue_retry(session_id)
        else:
            await asyncio.to_thread(
                store.update_diagram_analysis, session_id, {"status": "pending"}
            )
        return JSONResponse({"status": "pending"}, status_code=200)

    async def _retry_scoring(
        session_id: str,
        *,
        expected_mode: str,
        kind: str,
        label: str,
    ) -> Response:
        if (err := _validate_id(session_id)) is not None:
            return err
        record = await asyncio.to_thread(store.get_session, session_id)
        if record is None or record.get("mode") != expected_mode:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        ready_reason = get_ready_reason()
        if ready_reason in RESIDENCY_NOT_READY_REASONS:
            return JSONResponse(not_ready_payload(ready_reason), status_code=503)
        if get_live_session_id() is not None:
            return JSONResponse(
                {
                    "code": "live_session",
                    "detail": f"Cannot retry {label} while a live session is active.",
                },
                status_code=409,
            )
        block = record.get(kind)
        status = block.get("status") if isinstance(block, dict) else "none"
        if status in ("pending", "running") or (
            analysis_coordinator is not None
            and analysis_coordinator.is_session_active(session_id, kind=kind)
        ):
            return JSONResponse(
                {
                    "code": "scoring_in_progress",
                    "detail": f"{label.capitalize()} is already pending or running.",
                },
                status_code=409,
            )
        if analysis_coordinator is not None:
            await analysis_coordinator.enqueue_retry(session_id, kind=kind)
        else:
            await asyncio.to_thread(
                store.update_session_fields, session_id, {kind: {"status": "pending"}}
            )
        return JSONResponse({"status": "pending"}, status_code=200)

    @app.post("/api/sessions/{session_id}/scorecard/retry")
    async def retry_scorecard(session_id: str) -> Response:
        return await _retry_scoring(
            session_id,
            expected_mode="system_design",
            kind="scorecard",
            label="scorecard",
        )

    @app.post("/api/sessions/{session_id}/written-evaluation/retry")
    async def retry_written_evaluation(session_id: str) -> Response:
        return await _retry_scoring(
            session_id,
            expected_mode="toastmasters",
            kind="written_evaluation",
            label="written evaluation",
        )

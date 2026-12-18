import asyncio
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.datastructures import UploadFile

from voice_agent.config.analysis import MAX_IMAGE_QUESTION_CHARS, MAX_IMAGE_UPLOAD_BYTES
from voice_agent.http.models_api import RESIDENCY_NOT_READY_REASONS, not_ready_payload
from voice_agent.storage.images import (
    ImageValidationError,
    MaxImageReviewsError,
    create_image_review,
    delete_image_review,
    get_image_review,
    get_image_review_bytes,
    is_valid_image_id,
    list_image_reviews,
    public_image_review,
    update_image_review,
)
from voice_agent.storage.sessions import (
    PayloadTooLargeError,
    SessionNotFoundError,
    SessionStore,
    is_valid_session_id,
)


def _validate_session_id(session_id: str) -> JSONResponse | None:
    if not is_valid_session_id(session_id):
        return JSONResponse({"detail": "invalid session id"}, status_code=400)
    return None


def _validate_image_id(image_id: str) -> JSONResponse | None:
    if not is_valid_image_id(image_id):
        return JSONResponse({"detail": "invalid image id"}, status_code=400)
    return None


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes | None:
    buf = bytearray()
    while True:
        chunk = await upload.read(65536)
        if not chunk:
            break
        if len(buf) + len(chunk) > max_bytes:
            return None
        buf.extend(chunk)
    return bytes(buf)


def register_image_review_routes(
    app: FastAPI,
    *,
    store: SessionStore,
    get_live_session_id: Callable[[], str | None] = lambda: None,
    analysis_coordinator: Any | None = None,
    get_ready_reason: Callable[[], str | None] = lambda: None,
) -> None:
    def _check_slot_available() -> JSONResponse | None:
        ready_reason = get_ready_reason()
        if ready_reason in RESIDENCY_NOT_READY_REASONS:
            return JSONResponse(not_ready_payload(ready_reason), status_code=503)
        if get_live_session_id() is not None:
            return JSONResponse(
                {
                    "code": "live_session",
                    "detail": "Cannot run image review while a live session is active.",
                },
                status_code=409,
            )
        if analysis_coordinator is not None and analysis_coordinator.is_busy():
            return JSONResponse(
                {
                    "code": "analysis_busy",
                    "detail": "Another analysis job is already running. Try again in a moment.",
                },
                status_code=409,
            )
        return None

    @app.get("/api/sessions/{session_id}/image-reviews")
    async def get_reviews(session_id: str) -> Response:
        if (err := _validate_session_id(session_id)) is not None:
            return err
        try:
            items = await asyncio.to_thread(list_image_reviews, store, session_id)
        except SessionNotFoundError:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        return JSONResponse([public_image_review(session_id, item) for item in items])

    @app.post("/api/sessions/{session_id}/image-reviews")
    async def create_review(session_id: str, request: Request) -> Response:
        if (err := _validate_session_id(session_id)) is not None:
            return err
        if not await asyncio.to_thread(store.session_exists, session_id):
            return JSONResponse({"detail": "session not found"}, status_code=404)
        if (busy_err := _check_slot_available()) is not None:
            return busy_err
        try:
            form = await request.form()
        except Exception:
            return JSONResponse({"detail": "invalid multipart form data"}, status_code=400)
        raw_question = form.get("question")
        question = raw_question if isinstance(raw_question, str) else ""
        if len(question.strip()) > MAX_IMAGE_QUESTION_CHARS:
            return JSONResponse(
                {
                    "code": "question_too_long",
                    "detail": f"Question must be {MAX_IMAGE_QUESTION_CHARS} characters or fewer.",
                },
                status_code=400,
            )
        raw_use_diag = form.get("use_session_diagram")
        use_diagram = isinstance(raw_use_diag, str) and raw_use_diag.strip().lower() in (
            "1",
            "true",
            "yes",
        )
        if use_diagram:
            image_bytes = await asyncio.to_thread(store.get_diagram_png, session_id)
            if image_bytes is None:
                return JSONResponse({"detail": "diagram png not found"}, status_code=404)
            filename = "diagram.png"
        else:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                return JSONResponse({"detail": "image file is required"}, status_code=400)
            read_bytes = await _read_upload_bounded(upload, MAX_IMAGE_UPLOAD_BYTES)
            if read_bytes is None:
                return JSONResponse(
                    {"code": "file_too_large", "detail": "Image exceeds 10 MB limit."},
                    status_code=413,
                )
            image_bytes = read_bytes
            filename = upload.filename or "image.png"
        try:
            review = await asyncio.to_thread(
                create_image_review,
                store,
                session_id,
                image_bytes=image_bytes,
                filename=filename,
                question=question,
            )
        except SessionNotFoundError:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        except PayloadTooLargeError as exc:
            return JSONResponse({"code": "file_too_large", "detail": str(exc)}, status_code=413)
        except ImageValidationError as exc:
            return JSONResponse({"code": exc.code, "detail": exc.message}, status_code=400)
        except MaxImageReviewsError as exc:
            return JSONResponse(
                {"code": "max_reviews_reached", "detail": str(exc)}, status_code=409
            )
        if analysis_coordinator is not None:
            await analysis_coordinator.enqueue_image_review(session_id, review["id"])
        return JSONResponse(public_image_review(session_id, review), status_code=201)

    @app.get("/api/sessions/{session_id}/image-reviews/{image_id}/image")
    async def get_review_image(session_id: str, image_id: str) -> Response:
        if (err := _validate_session_id(session_id)) is not None:
            return err
        if (err := _validate_image_id(image_id)) is not None:
            return err
        try:
            data = await asyncio.to_thread(get_image_review_bytes, store, session_id, image_id)
        except SessionNotFoundError:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        if data is None:
            return JSONResponse({"detail": "image review not found"}, status_code=404)
        raw, media_type = data
        return Response(content=raw, media_type=media_type)

    @app.delete("/api/sessions/{session_id}/image-reviews/{image_id}")
    async def remove_review(session_id: str, image_id: str) -> Response:
        if (err := _validate_session_id(session_id)) is not None:
            return err
        if (err := _validate_image_id(image_id)) is not None:
            return err
        if analysis_coordinator is not None:
            analysis_coordinator.on_image_review_deleted(session_id, image_id)
        deleted = await asyncio.to_thread(delete_image_review, store, session_id, image_id)
        if not deleted:
            return JSONResponse({"detail": "image review not found"}, status_code=404)
        return Response(status_code=204)

    @app.post("/api/sessions/{session_id}/image-reviews/{image_id}/retry")
    async def retry_review(session_id: str, image_id: str) -> Response:
        if (err := _validate_session_id(session_id)) is not None:
            return err
        if (err := _validate_image_id(image_id)) is not None:
            return err
        try:
            review = await asyncio.to_thread(get_image_review, store, session_id, image_id)
        except SessionNotFoundError:
            return JSONResponse({"detail": "session not found"}, status_code=404)
        if review is None:
            return JSONResponse({"detail": "image review not found"}, status_code=404)
        if (busy_err := _check_slot_available()) is not None:
            return busy_err
        if review["status"] in ("pending", "running") or (
            analysis_coordinator is not None
            and analysis_coordinator.is_session_active(
                session_id, kind="image_review", image_id=image_id
            )
        ):
            return JSONResponse(
                {
                    "code": "analysis_in_progress",
                    "detail": "Image review is already pending or running.",
                },
                status_code=409,
            )
        await asyncio.to_thread(
            update_image_review,
            store,
            session_id,
            image_id,
            {"status": "pending", "error": None},
        )
        if analysis_coordinator is not None:
            await analysis_coordinator.enqueue_image_review(session_id, image_id)
        updated = await asyncio.to_thread(get_image_review, store, session_id, image_id)
        if updated is None:
            return JSONResponse({"detail": "image review not found"}, status_code=404)
        return JSONResponse(public_image_review(session_id, updated), status_code=200)

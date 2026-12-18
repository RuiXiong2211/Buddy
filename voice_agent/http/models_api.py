import asyncio
import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response

from voice_agent.models.residency import ModelResidency, ResidencyConflictError
from voice_agent.storage.settings import ALLOWED_IDLE_UNLOAD_S, is_valid_idle_unload_s

RESIDENCY_NOT_READY_REASONS = ("models_unloaded", "models_loading", "models_unloading")


def not_ready_payload(reason: str | None) -> dict[str, str]:
    if reason == "models_unloaded":
        msg = "Models are unloaded. Load them to continue."
        return {"code": "models_unloaded", "message": msg, "detail": msg}
    if reason == "models_loading":
        msg = "Models are loading. Try again in a moment."
        return {"code": "models_loading", "message": msg, "detail": msg}
    if reason == "models_unloading":
        msg = "Models are unloading. Try again in a moment."
        return {"code": "models_unloading", "message": msg, "detail": msg}
    msg = "Models are still warming up."
    return {"code": "models_warming_up", "message": msg, "detail": msg}


def _invalid(message: str) -> JSONResponse:
    return JSONResponse({"code": "invalid_request", "message": message}, status_code=422)


def _parse_load_body(raw_body: bytes) -> tuple[bool | None, JSONResponse | None]:
    if not raw_body.strip():
        return False, None
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, _invalid("Request body must be valid JSON.")
    if not isinstance(payload, dict):
        return None, _invalid("Request body must be a JSON object.")
    force = payload.get("force", False)
    if not isinstance(force, bool):
        return None, _invalid("force must be a boolean.")
    return force, None


def _parse_settings_body(raw_body: bytes) -> tuple[int | None, JSONResponse | None]:
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None, _invalid("Request body must be valid JSON.")
    if not isinstance(payload, dict):
        return None, _invalid("Request body must be a JSON object.")
    if "idle_unload_s" not in payload:
        return None, _invalid("idle_unload_s is required.")
    value = payload["idle_unload_s"]
    if not is_valid_idle_unload_s(value):
        allowed = ", ".join(str(v) for v in ALLOWED_IDLE_UNLOAD_S)
        return None, _invalid(f"idle_unload_s must be one of: {allowed}.")
    return int(value), None


def _conflict_response(exc: ResidencyConflictError) -> JSONResponse:
    body: dict[str, Any] = {"code": exc.code, "message": exc.message, **exc.details}
    return JSONResponse(body, status_code=409)


def register_models_routes(app: FastAPI, *, residency: ModelResidency) -> None:
    app.state.model_residency = residency

    @app.get("/api/models")
    async def get_models() -> Response:
        return JSONResponse(residency.status())

    @app.post("/api/models/load")
    async def post_models_load(request: Request) -> Response:
        force, err = _parse_load_body(await request.body())
        if err is not None or force is None:
            return err or _invalid("Invalid request.")
        was_loaded = residency.is_loaded
        try:
            status = await residency.request_load(force=force)
        except ResidencyConflictError as exc:
            return _conflict_response(exc)
        return JSONResponse(status, status_code=200 if was_loaded else 202)

    @app.post("/api/models/unload")
    async def post_models_unload() -> Response:
        try:
            status = await residency.unload(check_busy=True)
        except ResidencyConflictError as exc:
            return _conflict_response(exc)
        return JSONResponse(status, status_code=200)

    @app.put("/api/models/settings")
    async def put_models_settings(request: Request) -> Response:
        idle_s, err = _parse_settings_body(await request.body())
        if err is not None or idle_s is None:
            return err or _invalid("Invalid request.")
        try:
            status = await asyncio.to_thread(residency.set_idle_unload_s, idle_s)
        except ValueError as exc:
            return _invalid(str(exc))
        return JSONResponse(status, status_code=200)

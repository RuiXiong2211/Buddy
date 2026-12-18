import logging
import mimetypes
import secrets
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from starlette.routing import BaseRoute, Match, NoMatchFound
from starlette.types import Receive, Scope, Send

from voice_agent.config.chat import CHAT_CONTEXT_TOKEN_BUDGET, CHAT_KEEPALIVE_INTERVAL_S
from voice_agent.config.modes import ModeConfig, PersonaConfig, load_personas
from voice_agent.http.audio_api import register_audio_routes
from voice_agent.http.chat_api import ChatCoordinator, register_chat_routes
from voice_agent.http.image_reviews_api import register_image_review_routes
from voice_agent.http.middleware import (
    DEFAULT_PORT,
    SESSION_COOKIE_NAME,
    BodyLimitMiddleware,
    LocalOriginHostMiddleware,
)
from voice_agent.http.models_api import RESIDENCY_NOT_READY_REASONS, register_models_routes
from voice_agent.http.personas_api import DEFAULT_PREVIEW_DIR, register_personas_routes
from voice_agent.http.search_api import register_search_routes
from voice_agent.http.sessions_api import register_sessions_routes
from voice_agent.http.topics_api import register_topics_routes
from voice_agent.http.transfer_api import register_transfer_routes
from voice_agent.models.protocols import LLM, TTS
from voice_agent.models.residency import ModelResidency
from voice_agent.search.index import SearchIndex
from voice_agent.storage.sessions import SessionStore

logger = logging.getLogger(__name__)

DEFAULT_WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "app" / "dist"
STUB_INDEX_HTML = "<!doctype html><html><body>Buddy</body></html>"
FAVICON_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    '<rect width="32" height="32" rx="8" fill="#1f2937"/>'
    '<circle cx="16" cy="16" r="8" fill="#38bdf8"/>'
    "</svg>"
)

_MEDIA_TYPES: dict[str, str] = {
    ".html": "text/html",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".woff2": "font/woff2",
    ".woff": "font/woff",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".wasm": "application/wasm",
    ".txt": "text/plain",
    ".map": "application/json",
}

_TRAVERSAL_TOKENS = ("..", "%2e%2e", "%2e.", ".%2e", "%5c", "\\", "%00", "\x00")


def _media_type_for(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _MEDIA_TYPES:
        return _MEDIA_TYPES[ext]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def _has_traversal(path: str, raw_path: bytes) -> bool:
    raw_lower = raw_path.decode("latin-1").lower()
    if any(token in raw_lower for token in _TRAVERSAL_TOKENS):
        return True
    unquoted = unquote(raw_lower)
    if ".." in unquoted.split("/") or "\\" in unquoted or "\x00" in unquoted:
        return True
    return ".." in path.split("/") or "\\" in path or "\x00" in path


def _resolve_static_file(root: Path, path: str) -> Path | None:
    rel = path.lstrip("/")
    if not rel:
        return None
    try:
        candidate = (root / rel).resolve()
    except OSError:
        return None
    if candidate == root or not candidate.is_relative_to(root):
        return None
    if not candidate.is_file():
        return None
    return candidate


CONTENT_SECURITY_POLICY = "; ".join(
    (
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' data: blob:",
        "font-src 'self' data:",
        "media-src 'self' blob:",
        "connect-src 'self' ws://127.0.0.1:* ws://localhost:* data: blob:",
        "worker-src 'self' blob:",
        "object-src 'none'",
        "base-uri 'self'",
        "form-action 'self'",
        "frame-ancestors 'none'",
    )
)
CSP_HEADER = "Content-Security-Policy"


def _set_html_headers(response: Response) -> Response:
    response.headers[CSP_HEADER] = CONTENT_SECURITY_POLICY
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-cache"
    return response


def _set_session_cookie(response: Response, token: str) -> Response:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="strict",
        path="/",
    )
    return response


class _StaticDistRoute(BaseRoute):
    def __init__(self, root: Path | None, token: str) -> None:
        self._root = root.resolve() if root is not None and root.is_dir() else None
        self._token = token

    def matches(self, scope: Scope) -> tuple[Match, Scope]:
        if scope["type"] != "http":
            return Match.NONE, {}
        method = str(scope.get("method", "")).upper()
        if method not in ("GET", "HEAD"):
            return Match.NONE, {}
        path = str(scope.get("path", ""))
        if path in ("", "/", "/health", "/ws") or path == "/api" or path.startswith("/api/"):
            return Match.NONE, {}
        raw_path = scope.get("raw_path") or b""
        if _has_traversal(path, raw_path):
            return Match.FULL, {"_static_forbidden": True}
        if self._root is None:
            return Match.NONE, {}
        target = _resolve_static_file(self._root, path)
        if target is None:
            return Match.NONE, {}
        return Match.FULL, {"_static_target": target}

    def url_path_for(self, name: str, /, **path_params: Any) -> Any:
        raise NoMatchFound(name, path_params)

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("_static_forbidden"):
            resp: Response = PlainTextResponse("Forbidden", status_code=403)
            await resp(scope, receive, send)
            return
        target: Path = scope["_static_target"]
        resp = FileResponse(target, media_type=_media_type_for(target))
        if self._root is not None and target == self._root / "index.html":
            _set_html_headers(_set_session_cookie(resp, self._token))
        await resp(scope, receive, send)


def create_app(
    *,
    port: int = DEFAULT_PORT,
    session_token: str | None = None,
    ws_manager: Any | None = None,
    ready: bool | None = None,
    lifespan: Any | None = None,
    web_dist_dir: Path | None = DEFAULT_WEB_DIST,
    session_store: SessionStore | None = None,
    get_llm: Callable[[], LLM | None] | None = None,
    get_tts: Callable[[], TTS | None] | None = None,
    modes: Mapping[str, ModeConfig] | None = None,
    personas: Mapping[str, PersonaConfig] | None = None,
    chat_coordinator: ChatCoordinator | None = None,
    analysis_coordinator: Any | None = None,
    audio_compressor: Any | None = None,
    search_index: SearchIndex | None = None,
    model_residency: ModelResidency | None = None,
    chat_keepalive_s: float = CHAT_KEEPALIVE_INTERVAL_S,
    chat_token_budget: int = CHAT_CONTEXT_TOKEN_BUDGET,
    preview_dir: Path | None = DEFAULT_PREVIEW_DIR,
) -> FastAPI:
    token = session_token or secrets.token_urlsafe(32)
    app = FastAPI(title="Buddy", lifespan=lifespan)
    app.state.session_token = token
    app.state.ready = ready
    app.state.ready_reason = "ready" if ready else ("warming_up" if ready is False else None)
    app.state.ws_manager = ws_manager
    app.state.session_store = session_store
    app.state.analysis_coordinator = analysis_coordinator
    app.add_middleware(BodyLimitMiddleware)
    app.add_middleware(
        LocalOriginHostMiddleware,
        port=port,
        session_token=token,
        cookie_name=SESSION_COOKIE_NAME,
    )

    dist_index = (web_dist_dir / "index.html") if web_dist_dir is not None else None
    if dist_index is None or not dist_index.is_file():
        logger.warning(
            "web client dist missing at %s; run scripts/check_web.sh or npm run build in web/app",
            web_dist_dir,
        )

    @app.get("/health")
    async def health() -> Any:
        state_ready = app.state.ready
        models_state = model_residency.state if model_residency is not None else None
        busy_reason = model_residency.busy_reason() if model_residency is not None else None
        if state_ready is None:
            payload: dict[str, Any] = {"status": "ok"}
            if models_state is not None:
                payload["models"] = models_state
            if busy_reason is not None:
                payload["busy_reason"] = busy_reason
            return payload
        if state_ready:
            payload = {"status": "ready", "ready": True}
            if models_state is not None:
                payload["models"] = models_state
            if busy_reason is not None:
                payload["busy_reason"] = busy_reason
            return payload
        payload = {"status": "warming_up", "ready": False}
        if models_state is not None:
            payload["models"] = models_state
        if busy_reason is not None:
            payload["busy_reason"] = busy_reason
        reason = getattr(app.state, "ready_reason", None)
        if reason == "analyzing":
            payload["reason"] = "analyzing_diagram"
        elif reason == "scoring":
            payload["reason"] = "scoring_session"
        elif reason in RESIDENCY_NOT_READY_REASONS:
            payload["reason"] = reason
        return JSONResponse(payload, status_code=503)

    @app.get("/")
    async def index() -> Response:
        if dist_index is not None and dist_index.is_file():
            page: Response = FileResponse(dist_index, media_type="text/html")
        else:
            page = HTMLResponse(STUB_INDEX_HTML)
        return _set_html_headers(_set_session_cookie(page, token))

    @app.get("/favicon.ico")
    async def favicon() -> Response:
        if web_dist_dir is not None:
            dist_icon = web_dist_dir / "favicon.ico"
            if dist_icon.is_file():
                return FileResponse(dist_icon, media_type="image/x-icon")
        return Response(
            content=FAVICON_SVG,
            media_type="image/svg+xml",
            headers={"Cache-Control": "public, max-age=86400"},
        )

    if ws_manager is not None:

        @app.websocket("/ws")
        async def ws_endpoint(websocket: WebSocket) -> None:
            await ws_manager.handle_websocket(websocket)

    if model_residency is not None:
        register_models_routes(app, residency=model_residency)

    if session_store is not None:
        live_id_fn = (
            (lambda: ws_manager.active_session_id) if ws_manager is not None else (lambda: None)
        )
        release_fn = (
            ws_manager.release_for_delete
            if ws_manager is not None and hasattr(ws_manager, "release_for_delete")
            else None
        )

        def ready_reason_fn() -> str | None:
            return getattr(app.state, "ready_reason", None)

        on_activity_fn = model_residency.record_activity if model_residency is not None else None
        register_sessions_routes(
            app,
            store=session_store,
            get_live_session_id=live_id_fn,
            release_detached_session=release_fn,
            analysis_coordinator=analysis_coordinator,
            audio_compressor=audio_compressor,
            get_ready_reason=ready_reason_fn,
        )
        resolved_search = search_index or SearchIndex(session_store)
        session_store.set_change_hooks(
            on_changed=resolved_search.index_session,
            on_deleted=resolved_search.delete_session,
        )
        app.state.search_index = resolved_search
        register_search_routes(app, search_index=resolved_search)
        register_transfer_routes(app, store=session_store)
        register_image_review_routes(
            app,
            store=session_store,
            get_live_session_id=live_id_fn,
            analysis_coordinator=analysis_coordinator,
            get_ready_reason=ready_reason_fn,
        )
        register_audio_routes(
            app,
            store=session_store,
            get_live_session_id=live_id_fn,
            compressor=audio_compressor,
        )
        llm_fn = get_llm or (lambda: getattr(getattr(app.state, "models", None), "llm", None))
        coord = register_chat_routes(
            app,
            store=session_store,
            get_llm=llm_fn,
            is_ready=lambda: app.state.ready is not False,
            get_live_session_id=live_id_fn,
            modes=modes,
            coordinator=chat_coordinator,
            keepalive_interval_s=chat_keepalive_s,
            token_budget=chat_token_budget,
            get_ready_reason=ready_reason_fn,
            on_activity=on_activity_fn,
        )
        register_topics_routes(
            app,
            store=session_store,
            get_llm=llm_fn,
            is_ready=lambda: app.state.ready is not False,
            get_live_session_id=live_id_fn,
            coordinator=coord,
            get_ready_reason=ready_reason_fn,
            on_activity=on_activity_fn,
        )
        tts_fn = get_tts or (lambda: getattr(getattr(app.state, "models", None), "tts", None))
        register_personas_routes(
            app,
            personas=load_personas() if personas is None else personas,
            get_tts=tts_fn,
            is_ready=lambda: app.state.ready is not False,
            get_live_session_id=live_id_fn,
            coordinator=coord,
            get_ready_reason=ready_reason_fn,
            on_activity=on_activity_fn,
            preview_dir=preview_dir,
        )

    app.router.routes.append(_StaticDistRoute(web_dist_dir, token))

    return app

import secrets
from http.cookies import CookieError, SimpleCookie

from starlette.types import ASGIApp, Message, Receive, Scope, Send

DEFAULT_PORT = 8765
SESSION_COOKIE_NAME = "va_session"
MAX_REQUEST_BODY_BYTES = 10 * 1024 * 1024
MAX_IMPORT_REQUEST_BODY_BYTES = 20 * 1024 * 1024
MAX_IMAGE_UPLOAD_REQUEST_BODY_BYTES = 11 * 1024 * 1024


def allowed_hosts(port: int = DEFAULT_PORT) -> frozenset[str]:
    return frozenset((f"127.0.0.1:{port}", f"localhost:{port}"))


def allowed_origins(port: int = DEFAULT_PORT) -> frozenset[str]:
    return frozenset((f"http://127.0.0.1:{port}", f"http://localhost:{port}"))


def host_allowed(host: str | None, port: int = DEFAULT_PORT) -> bool:
    return host is not None and host.lower() in allowed_hosts(port)


def origin_allowed(origin: str | None, port: int = DEFAULT_PORT) -> bool:
    return origin is not None and origin.lower() in allowed_origins(port)


def _header(scope: Scope, name: bytes) -> str | None:
    for key, value in scope.get("headers", ()):
        if key.lower() == name:
            return value.decode("latin-1")
    return None


def _has_valid_cookie(cookie_header: str | None, cookie_name: str, expected_token: str) -> bool:
    if not cookie_header:
        return False
    jar = SimpleCookie()
    try:
        jar.load(cookie_header)
    except CookieError:
        return False
    morsel = jar.get(cookie_name)
    if morsel is None:
        return False
    return secrets.compare_digest(morsel.value, expected_token)


async def _reject_http(send: Send, status: int = 403, body: bytes = b"Forbidden") -> None:
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [(b"content-type", b"text/plain; charset=utf-8")],
        }
    )
    await send({"type": "http.response.body", "body": body})


async def _reject_ws(send: Send) -> None:
    await send({"type": "websocket.close", "code": 1008})


class LocalOriginHostMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        *,
        port: int = DEFAULT_PORT,
        session_token: str,
        cookie_name: str = SESSION_COOKIE_NAME,
    ) -> None:
        self.app = app
        self.port = port
        self.session_token = session_token
        self.cookie_name = cookie_name

    def _is_api_path(self, path: str) -> bool:
        return path == "/api" or path.startswith("/api/")

    def _has_cookie(self, scope: Scope) -> bool:
        return _has_valid_cookie(_header(scope, b"cookie"), self.cookie_name, self.session_token)

    def _http_allowed(self, scope: Scope) -> bool:
        if not host_allowed(_header(scope, b"host"), self.port):
            return False
        origin = _header(scope, b"origin")
        if origin is not None and not origin_allowed(origin, self.port):
            return False
        if not self._is_api_path(str(scope.get("path", ""))):
            return True
        if str(scope.get("method", "")).upper() != "GET" and not origin_allowed(origin, self.port):
            return False
        return self._has_cookie(scope)

    def _ws_allowed(self, scope: Scope) -> bool:
        if not host_allowed(_header(scope, b"host"), self.port):
            return False
        return origin_allowed(_header(scope, b"origin"), self.port) and self._has_cookie(scope)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        scope_type = scope["type"]
        if scope_type == "http":
            if not self._http_allowed(scope):
                await _reject_http(send)
                return
            await self.app(scope, receive, send)
            return
        if scope_type == "websocket":
            if not self._ws_allowed(scope):
                await _reject_ws(send)
                return
            await self.app(scope, receive, send)
            return
        await self.app(scope, receive, send)


class _BodyTooLargeError(Exception):
    pass


class BodyLimitMiddleware:
    def __init__(self, app: ASGIApp, *, max_bytes: int = MAX_REQUEST_BODY_BYTES) -> None:
        self.app = app
        self.max_bytes = max_bytes

    def _limit_for(self, scope: Scope) -> int:
        path = str(scope.get("path", ""))
        if path == "/api/sessions/import":
            return max(self.max_bytes, MAX_IMPORT_REQUEST_BODY_BYTES)
        if path.startswith("/api/sessions/") and path.endswith("/image-reviews"):
            return max(self.max_bytes, MAX_IMAGE_UPLOAD_REQUEST_BODY_BYTES)
        return self.max_bytes

    def _declared_too_large(self, scope: Scope, limit: int) -> bool:
        declared = _header(scope, b"content-length")
        return declared is not None and declared.isdigit() and int(declared) > limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        limit = self._limit_for(scope)
        if self._declared_too_large(scope, limit):
            await _reject_http(send, 413, b"Payload Too Large")
            return
        received = 0
        started = False

        async def limited_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > limit:
                    raise _BodyTooLargeError
            return message

        async def tracking_send(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLargeError:
            if not started:
                await _reject_http(send, 413, b"Payload Too Large")

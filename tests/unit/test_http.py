import logging

import pytest
from fastapi import WebSocket
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from voice_agent.http import SESSION_COOKIE_NAME, create_app
from voice_agent.http.app import STUB_INDEX_HTML

pytestmark = pytest.mark.unit

BASE_URL = "http://127.0.0.1:8765"


def make_app():
    app = create_app(session_token="test-token")

    @app.get("/api/ping")
    async def api_ping():
        return {"ok": True}

    @app.post("/api/ping")
    async def api_ping_post():
        return {"ok": True}

    @app.put("/api/ping")
    async def api_ping_put():
        return {"ok": True}

    @app.delete("/api/ping")
    async def api_ping_delete():
        return {"ok": True}

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        await websocket.accept()
        await websocket.send_text("hello")
        await websocket.close()

    return app


def test_health_accepts_allowlisted_hosts():
    client = TestClient(make_app(), base_url=BASE_URL)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/health", headers={"Host": "localhost:8765"}).status_code == 200


@pytest.mark.parametrize(
    "host",
    [
        "evil.example:8765",
        "127.0.0.1:9999",
        "127.0.0.1",
        "localhost",
        "evil.example",
    ],
)
def test_rejects_non_allowlisted_host(host):
    client = TestClient(make_app(), base_url=BASE_URL)
    assert client.get("/health", headers={"Host": host}).status_code == 403


def test_index_sets_httponly_samesite_strict_session_cookie():
    client = TestClient(make_app(), base_url=BASE_URL)
    resp = client.get("/")
    assert resp.status_code == 200
    cookie = resp.headers["set-cookie"]
    assert f"{SESSION_COOKIE_NAME}=test-token" in cookie
    assert "HttpOnly" in cookie
    assert "SameSite=strict" in cookie or "SameSite=Strict" in cookie


def test_get_api_requires_session_cookie_even_with_allowed_origin_or_fetch_site():
    app = make_app()
    client = TestClient(app, base_url=BASE_URL)
    assert client.get("/api/ping").status_code == 403
    assert client.get("/api/ping", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    assert client.get("/api/ping", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 403
    assert client.get("/api/ping", headers={"Origin": "http://127.0.0.1:8765"}).status_code == 403
    assert client.get("/api/ping", headers={"Origin": "http://localhost:8765"}).status_code == 403

    assert client.get("/").status_code == 200
    assert client.get("/api/ping").status_code == 200
    assert client.get("/api/ping", headers={"Origin": "http://127.0.0.1:8765"}).status_code == 200
    assert client.get("/health").status_code == 200


def test_get_api_rejects_bogus_cookie_and_foreign_origin():
    client = TestClient(make_app(), base_url=BASE_URL)
    client.cookies.set(SESSION_COOKIE_NAME, "wrong-token")
    assert client.get("/api/ping").status_code == 403

    client.get("/")
    resp = client.get(
        "/api/ping",
        headers={"Origin": "http://evil.example", "Sec-Fetch-Site": "same-origin"},
    )
    assert resp.status_code == 403


def test_non_get_api_requires_allowlisted_origin_and_session_cookie():
    app = make_app()
    no_cookie = TestClient(app, base_url=BASE_URL)
    for method in ("post", "put", "delete"):
        fn = getattr(no_cookie, method)
        assert fn("/api/ping", headers={"Origin": "http://127.0.0.1:8765"}).status_code == 403
        assert fn("/api/ping", headers={"Origin": "http://localhost:8765"}).status_code == 403

    bad_cookie = TestClient(app, base_url=BASE_URL)
    bad_cookie.cookies.set(SESSION_COOKIE_NAME, "wrong-token")
    for method in ("post", "put", "delete"):
        fn = getattr(bad_cookie, method)
        assert fn("/api/ping", headers={"Origin": "http://127.0.0.1:8765"}).status_code == 403

    client = TestClient(app, base_url=BASE_URL)
    client.get("/")
    for method in ("post", "put", "delete"):
        fn = getattr(client, method)
        assert fn("/api/ping").status_code == 403
        assert fn("/api/ping", headers={"Sec-Fetch-Site": "same-origin"}).status_code == 403
        assert fn("/api/ping", headers={"Origin": "http://evil.example"}).status_code == 403
        assert fn("/api/ping", headers={"Origin": "http://127.0.0.1:8765"}).status_code == 200
        assert fn("/api/ping", headers={"Origin": "http://localhost:8765"}).status_code == 200


def test_websocket_accepts_allowlisted_origin_and_host_with_session_cookie():
    client = TestClient(make_app(), base_url=BASE_URL)
    cookie = {"Cookie": f"{SESSION_COOKIE_NAME}=test-token"}
    with client.websocket_connect(
        "/ws",
        headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765", **cookie},
    ) as ws:
        assert ws.receive_text() == "hello"
    with client.websocket_connect(
        "/ws",
        headers={"Host": "localhost:8765", "Origin": "http://localhost:8765", **cookie},
    ) as ws:
        assert ws.receive_text() == "hello"


def test_websocket_without_or_with_wrong_session_cookie_is_refused():
    client = TestClient(make_app(), base_url=BASE_URL)
    base = {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"}
    for extra in ({}, {"Cookie": f"{SESSION_COOKIE_NAME}=wrong-token"}):
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect("/ws", headers={**base, **extra}):
                pass
        assert exc_info.value.code == 1008


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "127.0.0.1:8765"},
        {"Host": "localhost:8765"},
        {"Host": "127.0.0.1:8765", "Origin": ""},
        {"Host": "127.0.0.1:8765", "Origin": "http://evil.example"},
        {"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:9999"},
        {"Host": "127.0.0.1:8765", "Origin": "https://127.0.0.1:8765"},
        {"Host": "evil.example:8765", "Origin": "http://127.0.0.1:8765"},
        {"Host": "", "Origin": "http://127.0.0.1:8765"},
    ],
)
def test_websocket_rejects_missing_or_foreign_origin_or_host(headers):
    client = TestClient(make_app(), base_url=BASE_URL)
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws", headers=headers):
            pass


def make_dist_dir(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "worklets").mkdir(parents=True)
    (dist / "index.html").write_text(
        '<!doctype html><html><body><script type="module" src="./assets/app.js">'
        "</script></body></html>",
        encoding="utf-8",
    )
    (dist / "assets" / "app.js").write_text("export const ok = true;\n", encoding="utf-8")
    (dist / "assets" / "app.css").write_text("body { margin: 0; }\n", encoding="utf-8")
    (dist / "assets" / "en.json").write_text('{"hello":"world"}', encoding="utf-8")
    (dist / "assets" / "font.woff2").write_bytes(b"wOF2\x00\x01")
    (dist / "assets" / "icon.svg").write_text(
        "<svg xmlns='http://www.w3.org/2000/svg'/>", encoding="utf-8"
    )
    (dist / "worklets" / "capture-worklet.js").write_text("class P {}\n", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("outside-dist", encoding="utf-8")
    return dist


def test_serves_built_index_with_cookie_and_static_assets_with_content_types(tmp_path):
    dist = make_dist_dir(tmp_path)
    app = create_app(session_token="static-token", web_dist_dir=dist)

    @app.get("/api/ping")
    async def api_ping():
        return {"ok": True}

    @app.websocket("/ws")
    async def ws_endpoint(websocket: WebSocket):
        await websocket.accept()
        await websocket.close()

    client = TestClient(app, base_url=BASE_URL)
    assert client.get("/api/ping").status_code == 403

    js_resp = client.get("/assets/app.js")
    assert js_resp.status_code == 200
    assert "javascript" in js_resp.headers["content-type"]
    assert "export const ok" in js_resp.text

    worklet_resp = client.get("/worklets/capture-worklet.js")
    assert worklet_resp.status_code == 200
    assert "javascript" in worklet_resp.headers["content-type"]

    json_resp = client.get("/assets/en.json")
    assert json_resp.status_code == 200
    assert json_resp.headers["content-type"].startswith("application/json")

    woff2_resp = client.get("/assets/font.woff2")
    assert woff2_resp.status_code == 200
    assert woff2_resp.headers["content-type"].startswith("font/woff2")
    assert woff2_resp.content == b"wOF2\x00\x01"

    svg_resp = client.get("/assets/icon.svg")
    assert svg_resp.status_code == 200
    assert svg_resp.headers["content-type"].startswith("image/svg+xml")

    css_resp = client.get("/assets/app.css")
    assert css_resp.status_code == 200
    assert css_resp.headers["content-type"].startswith("text/css")

    idx_resp = client.get("/")
    assert idx_resp.status_code == 200
    assert "./assets/app.js" in idx_resp.text
    cookie = idx_resp.headers["set-cookie"]
    assert f"{SESSION_COOKIE_NAME}=static-token" in cookie
    assert "HttpOnly" in cookie
    assert "SameSite=strict" in cookie or "SameSite=Strict" in cookie

    assert client.get("/api/ping").status_code == 200

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/ws",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://evil.example"},
        ):
            pass


def test_missing_dist_falls_back_to_stub_sets_cookie_and_logs_hint(tmp_path, caplog):
    missing = tmp_path / "does-not-exist"
    with caplog.at_level(logging.WARNING, logger="voice_agent.http.app"):
        app = create_app(session_token="stub-token", web_dist_dir=missing)
    assert any(
        "scripts/check_web.sh" in rec.message and "npm run build" in rec.message
        for rec in caplog.records
    )
    client = TestClient(app, base_url=BASE_URL)
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.text == STUB_INDEX_HTML
    assert f"{SESSION_COOKIE_NAME}=stub-token" in resp.headers["set-cookie"]


@pytest.mark.parametrize(
    "path",
    [
        "/../secret.txt",
        "/assets/../../secret.txt",
        "/%2e%2e/secret.txt",
        "/assets/%2e%2e/%2e%2e/secret.txt",
        "/assets/..%2f..%2fsecret.txt",
        "/assets/%2e%2e%2f%2e%2e%2fsecret.txt",
        "/assets/%5c..%5c..%5csecret.txt",
    ],
)
def test_static_serving_rejects_path_traversal(tmp_path, path):
    dist = make_dist_dir(tmp_path)
    app = create_app(session_token="trav-token", web_dist_dir=dist)
    client = TestClient(app, base_url=BASE_URL)
    resp = client.get(path)
    assert resp.status_code in (400, 403, 404)
    assert "outside-dist" not in resp.text


@pytest.mark.parametrize(
    "raw_path",
    [
        b"/../secret.txt",
        b"/assets/../../secret.txt",
        b"/%2e%2e/secret.txt",
        b"/assets/%2e%2e/%2e%2e/secret.txt",
        b"/assets/..%2f..%2fsecret.txt",
    ],
)
async def test_static_serving_rejects_raw_asgi_traversal(tmp_path, raw_path):
    dist = make_dist_dir(tmp_path)
    app = create_app(session_token="trav-token", web_dist_dir=dist)
    status = 0
    body = bytearray()

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        nonlocal status
        if msg["type"] == "http.response.start":
            status = msg["status"]
        elif msg["type"] == "http.response.body":
            body.extend(msg.get("body", b""))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": raw_path.decode("latin-1"),
        "raw_path": raw_path,
        "query_string": b"",
        "headers": [(b"host", b"127.0.0.1:8765")],
    }
    await app(scope, receive, send)
    assert status == 403
    assert b"outside-dist" not in body


def test_static_serving_rejects_symlink_escape(tmp_path):
    dist = make_dist_dir(tmp_path)
    escape = dist / "assets" / "escape.txt"
    escape.symlink_to(tmp_path / "secret.txt")
    app = create_app(session_token="sym-token", web_dist_dir=dist)
    client = TestClient(app, base_url=BASE_URL)
    resp = client.get("/assets/escape.txt")
    assert resp.status_code == 404
    assert "outside-dist" not in resp.text


def test_app_page_carries_content_security_policy_and_nosniff():
    client = TestClient(make_app(), base_url=BASE_URL)
    resp = client.get("/")
    policy = resp.headers["content-security-policy"]
    assert "default-src 'self'" in policy
    assert "script-src 'self'" in policy
    assert "worker-src 'self' blob:" in policy
    assert "frame-ancestors 'none'" in policy
    assert "object-src 'none'" in policy
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["cache-control"] == "no-cache"
    assert "content-security-policy" not in client.get("/health").headers


def test_favicon_served_with_svg_and_no_404(tmp_path):
    client = TestClient(
        create_app(session_token="fav-tok", web_dist_dir=tmp_path), base_url=BASE_URL
    )
    resp = client.get("/favicon.ico")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("image/svg+xml")
    assert "<svg" in resp.text


def test_app_title_and_stub_page_use_product_name():
    from voice_agent.http.app import create_app

    app = create_app(web_dist_dir=None)
    assert app.title == "Buddy"
    client = TestClient(app, base_url=BASE_URL)
    body = client.get("/").text
    assert "Buddy" in body
    assert "voice agent" not in body.lower()
    assert "voice agent" not in app.title.lower()
